"""Run the GPCR prediction pipeline from the command line in three steps.

    prepare   draft and validate the cases, write <run>/run_config.json (no GPU)
    predict   run one task = one case with one predictor (--index, or SLURM_ARRAY_TASK_ID);
              AF3 and Boltz are separate tasks and separate jobs
    analyze   define receptor-batch interfaces, score all finished cases, write one
              dataset.csv/json, copy structures to <run>/structures/, zip the run (no GPU)

On FarmShare, farmshare/submit.sh runs prepare and submits the predict array job and
the analyze job. Examples:

    python scripts/run_pipeline.py prepare --inputs inputs/ --run-dir ~/CS279_results/run1
    python scripts/run_pipeline.py predict --run-dir ~/CS279_results/run1 --index 0 \\
        --data-dir /scratch/users/$USER/cs279
    python scripts/run_pipeline.py analyze --run-dir ~/CS279_results/run1
"""

import argparse
import json
import os
from pathlib import Path
import shutil
import zipfile

from gpcr_pipeline import CaseSpec, PipelineSettings
from gpcr_pipeline.batch import analyze_run, finalize_task, predict_task, prepare_run
from gpcr_pipeline.drafting import draft_cases, print_draft

STRUCTURE_SUFFIXES = {'.cif', '.mmcif', '.pdb', '.ent'}
PREDICTOR_NAMES = {'af3': 'AF3', 'boltz1': 'Boltz-1', 'boltz2': 'Boltz-2'}


def structure_files(inputs):
    files = []
    for item in inputs:
        if item.is_dir():
            files.extend(sorted(p for p in item.iterdir() if p.suffix.lower() in STRUCTURE_SUFFIXES))
        else:
            files.append(item)
    if not files:
        raise SystemExit('No .cif, .mmcif, or .pdb files found in --inputs.')
    return [path.resolve() for path in files]


def load_cases(args, files):
    if args.cases_json is None:
        cases, skipped = draft_cases(files, include_auxiliary=args.include_auxiliary,
                                     cache_dir=args.data_dir / 'cache', keep_ccd=args.keep_ligand)
        print_draft(cases, skipped)
        if not cases:
            raise SystemExit('No usable structures: every file was skipped (see SKIPPED lines above).')
        return cases
    cases = []
    for entry in json.loads(args.cases_json.read_text()):
        values = {key: tuple(value) if isinstance(value, list) else value for key, value in entry.items()}
        values['structure'] = Path(values['structure']).resolve()
        cases.append(CaseSpec(**values))
    return cases


def command_prepare(args):
    files = structure_files(args.inputs)
    cases = load_cases(args, files)
    settings = PipelineSettings(
        output_dir=args.run_dir, cache_dir=args.data_dir / 'cache', seeds=tuple(args.seeds),
        num_recycles=args.recycles, num_diffusion_samples=args.samples,
        max_templates=args.max_templates, boltz_model=args.boltz_model)
    predictors = []
    if 'af3' in args.predictors:
        predictors.append('AF3')
    if 'boltz' in args.predictors:
        predictors.append(PREDICTOR_NAMES[args.boltz_model])
    config = prepare_run(args.run_dir, cases, predictors, settings, msa_dir=args.msa_dir)
    print(f'Prepared {len(config["cases"])} case(s), {len(config["tasks"])} task(s) in {args.run_dir.resolve()}:')
    for task in config['tasks']:
        print(f'  task {task["task"]}: {task["case"]} with {task["predictor"]}', flush=True)


def predictor_factory(data_dir, env_dir=None):
    """Weights in data_dir; environments and the AF3 runtime in env_dir (default: data_dir)."""
    env_dir = env_dir or data_dir

    def make(name, settings):
        if name == 'AF3':
            from gpcr_pipeline.af3 import AlphaFold3
            return AlphaFold3(env_dir / 'af3_runtime', data_dir / 'af3_weights', settings)
        from gpcr_pipeline.boltz import Boltz
        # A local Boltz cache next to the environments (RunPod setup) is used when present.
        local_cache = env_dir / 'boltz-cache'
        predictor = Boltz(env_dir / 'boltz_env', settings, local_cache if (local_cache / 'mols').exists() else None)
        if predictor.name != name:
            raise ValueError(f'{name} in run_config.json does not match boltz_model={settings.boltz_model}.')
        return predictor
    return make


def env_dir(args):
    return args.env_dir.resolve() if args.env_dir else None


def command_predict(args):
    index = args.index if args.index is not None else os.environ.get('SLURM_ARRAY_TASK_ID')
    if index is None:
        raise SystemExit('Give --index or run as a Slurm array task.')
    predict_task(args.run_dir, int(index), predictor_factory(args.data_dir.resolve(), env_dir(args)))


def write_results_zip(run_dir: Path) -> Path:
    """Compact zip: dataset, manifest, and the selected and experimental structures."""
    archive = run_dir.with_name(f'{run_dir.name}_results.zip')
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as handle:
        for name in ('dataset.csv', 'dataset.json', 'run_manifest.json'):
            if (run_dir / name).exists():
                handle.write(run_dir / name, f'{run_dir.name}/{name}')
        for path in sorted((run_dir / 'structures').glob('*')):
            handle.write(path, f'{run_dir.name}/structures/{path.name}')
    return archive


def command_finalize(args):
    finalize_task(args.run_dir, args.index, predictor_factory(args.data_dir.resolve(), env_dir(args)))


def command_analyze(args):
    run_dir = args.run_dir.resolve()
    analyze_run(run_dir)
    results = write_results_zip(run_dir)
    archive = shutil.make_archive(str(run_dir), 'zip', root_dir=run_dir.parent, base_dir=run_dir.name)
    print('Dataset:', run_dir / 'dataset.csv')
    print('Predicted structures:', run_dir / 'structures')
    print('Results zip (dataset and structures):', results)
    print('Full archive (all outputs):', archive)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)

    prepare = commands.add_parser('prepare', help='Draft and validate cases; write run_config.json.')
    prepare.add_argument('--inputs', type=Path, nargs='+', required=True,
                         help='Experimental structure files, or folders containing them.')
    prepare.add_argument('--run-dir', type=Path, required=True, help='New run folder.')
    prepare.add_argument('--data-dir', type=Path, required=True,
                         help='Folder from farmshare/setup.sbatch (used here for the cache location).')
    prepare.add_argument('--predictors', nargs='+', choices=['af3', 'boltz'], default=['af3', 'boltz'])
    prepare.add_argument('--seeds', type=int, nargs='+', default=[1])
    prepare.add_argument('--recycles', type=int, default=10)
    prepare.add_argument('--samples', type=int, default=2, help='Diffusion samples per seed (both predictors).')
    prepare.add_argument('--max-templates', type=int, default=0, help='0 = no templates.')
    prepare.add_argument('--boltz-model', choices=['boltz1', 'boltz2'], default='boltz1')
    prepare.add_argument('--include-auxiliary', action='store_true',
                         help='Keep stabilizing antibodies and other extra proteins in the prediction.')
    prepare.add_argument('--keep-ligand', nargs='+', default=[], metavar='CCD',
                         help='CCD codes to count as ligands even if on the additive list (e.g. PLM).')
    prepare.add_argument('--msa-dir', type=Path, default=None,
                         help='MSAs collected ahead of time (scripts/collect_msas.py).')
    prepare.add_argument('--cases-json', type=Path, default=None,
                         help='Explicit cases instead of the automatic draft: a JSON list of CaseSpec fields.')
    prepare.set_defaults(handler=command_prepare)

    predict = commands.add_parser('predict', help='Run one task (one case with one predictor).')
    predict.add_argument('--run-dir', type=Path, required=True)
    predict.add_argument('--data-dir', type=Path, required=True)
    predict.add_argument('--env-dir', type=Path, default=None,
                         help='Folder with af3_env, af3_runtime, boltz_env (default: --data-dir).')
    predict.add_argument('--index', type=int, default=None, help='Task number; default SLURM_ARRAY_TASK_ID.')
    predict.set_defaults(handler=command_predict)

    finalize = commands.add_parser('finalize', help='Recover a Boltz task whose predictions finished but '
                                   'were not selected (no GPU; run on the login node).')
    finalize.add_argument('--run-dir', type=Path, required=True)
    finalize.add_argument('--data-dir', type=Path, required=True)
    finalize.add_argument('--env-dir', type=Path, default=None)
    finalize.add_argument('--index', type=int, required=True, help='Task number.')
    finalize.set_defaults(handler=command_finalize)

    analyze = commands.add_parser('analyze', help='Score finished cases and write the dataset.')
    analyze.add_argument('--run-dir', type=Path, required=True)
    analyze.set_defaults(handler=command_analyze)
    return parser.parse_args()


def main():
    args = parse_args()
    args.handler(args)


if __name__ == '__main__':
    main()
