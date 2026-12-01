"""Batch runs for clusters: prepare once, predict each case as its own job, analyze at the end.

Each task is one case with one predictor, so AF3 and Boltz run as separate jobs.

Run folder layout:

    run_config.json            settings, predictors, cases, tasks, template exclusions (from prepare)
    cases/<case>/              experimental copy, input_audit.json, one folder per predictor
    receptor_interfaces/       G-protein interface per receptor batch (from analyze)
    dataset.csv, dataset.json  one table for all analyzed cases (from analyze)
    run_manifest.json          settings, versions, interfaces, incomplete and failed cases
    structures/                <case>_<predictor>.cif and <case>_experimental.cif

Predictions are independent of each other and of the interface definition, so they can
run in any order and in parallel. The interface is defined in analyze from all
experimental structures of the batch. Rerunning a task skips a predictor that already
finished; rerunning analyze rebuilds the table from the saved predictions.
"""

from dataclasses import asdict, fields
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import traceback

from .affinity import ProdigyAffinity
from .inputs import case_job_name, prepare_case
from .models import CaseSpec, PipelineSettings
from .msa import attach_msas
from .pipeline import (build_manifest, check_settings, define_batch_interfaces, receptor_accessions_for,
                       score_case, template_exclusions, write_case_inputs, write_dataset, write_json)
from .structures import load_structure
from .templates import PdbTemplateSearch

CONFIG = 'run_config.json'
PATH_SETTINGS = {'output_dir', 'cache_dir'}


def _settings_from_dict(values: dict) -> PipelineSettings:
    known = {field.name for field in fields(PipelineSettings)}
    converted = {}
    for key, value in values.items():
        if key not in known:
            raise ValueError(f'Unknown setting in {CONFIG}: {key}')
        if key in PATH_SETTINGS:
            value = Path(value)
        elif isinstance(value, list):
            value = tuple(value)
        converted[key] = value
    return PipelineSettings(**converted)


def _case_from_dict(values: dict) -> CaseSpec:
    converted = {key: tuple(value) if isinstance(value, list) else value for key, value in values.items()}
    converted['structure'] = Path(converted['structure'])
    return CaseSpec(**converted)


def load_config(run_dir: Path) -> dict:
    config = json.loads((Path(run_dir) / CONFIG).read_text())
    config['settings'] = _settings_from_dict(config['settings'])
    config['cases'] = [_case_from_dict(case) for case in config['cases']]
    return config


def prepare_run(run_dir: Path, cases, predictor_names, settings: PipelineSettings, template_search=None,
                msa_dir: Path | None = None) -> dict:
    """Validate the cases and write run_config.json. No GPU work.

    msa_dir: MSAs collected ahead of time (scripts/collect_msas.py); files for these cases
    are copied into the run, and predictions use them instead of querying the server.
    """
    run_dir = Path(run_dir).resolve()
    if (run_dir / CONFIG).exists():
        raise FileExistsError(f'{run_dir} already contains a run. Use a new run folder.')
    cases = [CaseSpec(**{**asdict(case), 'structure': Path(case.structure).resolve()}) for case in cases]
    if not cases:
        raise ValueError('Choose at least one experimental structure.')
    if not predictor_names or len(set(predictor_names)) != len(predictor_names):
        raise ValueError('Provide one or more distinct predictors.')
    settings = PipelineSettings(**{**asdict(settings), 'output_dir': run_dir})
    check_settings(settings)
    references = [load_structure(case.structure) for case in cases]
    receptor_accessions, _ = receptor_accessions_for(cases, references)
    names = [case_job_name(case, data) for case, data in zip(cases, references)]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f'Duplicate case IDs {duplicates}. Set distinct case_id values for different selections.')
    search, excluded = template_exclusions(settings, references, receptor_accessions, template_search)
    run_dir.mkdir(parents=True, exist_ok=True)
    # Case folders and inputs are written once here, so parallel predictor jobs never write the same files.
    with_msas = []
    for spec in cases:
        case = prepare_case(spec, settings, search)
        case_dir = run_dir / 'cases' / case.job_name
        case_dir.mkdir(parents=True, exist_ok=True)
        write_case_inputs(case, case_dir)
        source = Path(msa_dir) / f'{case.job_name}.json' if msa_dir else None
        if source and source.exists():
            msas = json.loads(source.read_text())
            attach_msas(case.fold_input, msas)  # Checks that chains and sequences match.
            (run_dir / 'msas').mkdir(exist_ok=True)
            shutil.copyfile(source, run_dir / 'msas' / source.name)
            with_msas.append(case.job_name)
    if msa_dir:
        print(f'Collected MSAs for {len(with_msas)} of {len(cases)} case(s)'
              + ('' if len(with_msas) == len(cases) else '; the others query the ColabFold server'), flush=True)
    tasks = [{'task': index * len(predictor_names) + position, 'case_index': index, 'case': name,
              'predictor': predictor}
             for index, name in enumerate(names) for position, predictor in enumerate(predictor_names)]
    config = {'created': datetime.now(timezone.utc).isoformat(), 'predictors': list(predictor_names),
              'settings': asdict(settings), 'excluded_template_ids': sorted(excluded),
              'cases': [asdict(case) for case in cases], 'case_ids': names, 'tasks': tasks,
              'collected_msas': with_msas}
    write_json(run_dir / CONFIG, config)
    return config


def _finished(predictor_dir: Path) -> bool:
    return (predictor_dir / 'selected' / 'model.cif').exists()


def predict_task(run_dir: Path, task: int, make_predictor) -> None:
    """Run one task: one case with one predictor. Each task is its own GPU job.

    `make_predictor(name, settings)` builds the predictor named in the task. A predictor
    that already finished for this case is skipped.
    """
    run_dir = Path(run_dir).resolve()
    config = load_config(run_dir)
    settings, cases, tasks = config['settings'], config['cases'], config['tasks']
    if not 0 <= task < len(tasks):
        raise IndexError(f'Task {task} is outside 0..{len(tasks) - 1}.')
    entry = tasks[task]
    spec = cases[entry['case_index']]
    case_dir = run_dir / 'cases' / entry['case']
    predictor_dir = case_dir / entry['predictor']
    print(f'Task {task}: {entry["case"]} with {entry["predictor"]} ({spec.structure})', flush=True)
    if _finished(predictor_dir):
        print(f'{entry["predictor"]}: already finished, skipped.', flush=True)
        return
    search = None
    if settings.max_templates > 0:
        search = PdbTemplateSearch(settings.cache_dir / 'templates', set(config['excluded_template_ids']),
                                   settings.max_templates, settings.max_template_date)
    case = prepare_case(spec, settings, search)
    msa_file = run_dir / 'msas' / f'{entry["case"]}.json'
    if msa_file.exists():
        attach_msas(case.fold_input, json.loads(msa_file.read_text()))
        print('Using MSAs collected ahead of time (no ColabFold query).', flush=True)
    if predictor_dir.exists():
        # Keep an earlier failed attempt for its logs instead of deleting it.
        stamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
        predictor_dir.rename(case_dir / f'{entry["predictor"]}.failed_{stamp}')
    make_predictor(entry['predictor'], settings).predict(case, predictor_dir)
    print(f'{entry["predictor"]}: finished.', flush=True)


def finalize_task(run_dir: Path, task: int, make_predictor) -> None:
    """Finish a Boltz task whose predictions exist but were never selected (no GPU, seconds)."""
    run_dir = Path(run_dir).resolve()
    config = load_config(run_dir)
    entry = config['tasks'][task]
    predictor_dir = run_dir / 'cases' / entry['case'] / entry['predictor']
    if _finished(predictor_dir):
        print(f'Task {task} ({entry["predictor"]}) is already finished.', flush=True)
        return
    predictor = make_predictor(entry['predictor'], config['settings'])
    if not hasattr(predictor, 'finalize'):
        raise ValueError(f'{entry["predictor"]} has no recovery step; rerun the task instead.')
    selected = predictor.finalize(predictor_dir, entry['case'])
    print(f'Task {task}: {entry["case"]} with {entry["predictor"]} recovered '
          f'(seed {selected.seed}, sample {selected.sample}, score {selected.ranking_score:.4f}).', flush=True)


def collect_structures(run_dir: Path, case_ids, predictor_names) -> Path:
    destination = Path(run_dir) / 'structures'
    destination.mkdir(exist_ok=True)
    for case_id in case_ids:
        case_dir = Path(run_dir) / 'cases' / case_id
        for experimental in case_dir.glob('experimental.*'):
            shutil.copyfile(experimental, destination / f'{case_id}_experimental{experimental.suffix}')
        for name in predictor_names:
            model = case_dir / name / 'selected' / 'model.cif'
            if model.exists():
                shutil.copyfile(model, destination / f'{case_id}_{name}.cif')
    return destination


def analyze_run(run_dir: Path, affinity=None) -> dict:
    """Build the dataset from all finished predictions. Incomplete or failing cases are reported, not fatal."""
    run_dir = Path(run_dir).resolve()
    config = load_config(run_dir)
    settings, cases, names = config['settings'], config['cases'], config['predictors']
    references = [load_structure(case.structure) for case in cases]
    receptor_accessions, case_accessions = receptor_accessions_for(cases, references)
    interfaces, batch_manifest = define_batch_interfaces(cases, references, case_accessions, settings,
                                                         run_dir / 'receptor_interfaces')
    affinity = affinity or ProdigyAffinity(settings.temperature_c)
    rows, analyzed, incomplete, failed = [], [], [], []
    for spec, accessions, case_id in zip(cases, case_accessions, config['case_ids'], strict=True):
        case_dir = run_dir / 'cases' / case_id
        missing = [name for name in names if not _finished(case_dir / name)]
        if missing:
            missing_tasks = [t['task'] for t in config['tasks'] if t['case'] == case_id and t['predictor'] in missing]
            incomplete.append({'case': case_id, 'structure': str(spec.structure), 'missing_predictors': missing,
                               'tasks': missing_tasks})
            continue
        try:
            case = prepare_case(spec, settings, None)  # Chain mapping only; templates do not affect scoring.
            structures = [(name, case_dir / name / 'selected' / 'model.cif', case_dir / name) for name in names]
            case_rows = score_case(case, accessions, interfaces[accessions], structures, settings, affinity)
            write_json(case_dir / 'datapoints.json', case_rows)
            rows.extend(case_rows)
            analyzed.append(case_id)
        except Exception as error:  # Report and continue with the other cases.
            failed.append({'case': case_id, 'structure': str(spec.structure), 'type': type(error).__name__,
                           'message': str(error), 'traceback': traceback.format_exc()})
    write_dataset(rows, run_dir)
    write_json(run_dir / 'run_manifest.json', build_manifest(
        settings, names, set(config['excluded_template_ids']), receptor_accessions, cases, batch_manifest,
        analyzed_cases=analyzed, incomplete_cases=incomplete, failed_cases=failed))
    collect_structures(run_dir, analyzed, names)
    summary = {'analyzed': len(analyzed), 'incomplete': len(incomplete), 'failed': len(failed), 'cases': len(cases)}
    print(f'Analyzed {summary["analyzed"]} of {summary["cases"]} cases; '
          f'{summary["incomplete"]} incomplete, {summary["failed"]} failed (see run_manifest.json).', flush=True)
    for item in incomplete:
        print(f'  incomplete: {item["case"]} missing {", ".join(item["missing_predictors"])} '
              f'(tasks {",".join(map(str, item["tasks"]))})', flush=True)
    if incomplete:
        tasks = ','.join(str(t) for item in incomplete for t in item['tasks'])
        print(f'  rerun with: sbatch --array={tasks} farmshare/predict.sbatch {run_dir}', flush=True)
    for item in failed:
        print(f'  failed: {item["case"]}: {item["type"]}: {item["message"]}', flush=True)
    return summary
