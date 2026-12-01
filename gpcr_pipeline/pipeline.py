"""Batch orchestration and dataset output, independent of the predictor backend."""

from dataclasses import asdict
import hashlib
import importlib.metadata
import json
import csv
from pathlib import Path
import re
import shutil
import subprocess

from .affinity import ProdigyAffinity, write_affinity_pair
from .inputs import prepare_case
from .interfaces import define_interface, interface_rmsds, natural_positions
from .metrics import measure
from .models import PipelineSettings
from .structures import load_structure
from .templates import PdbTemplateSearch


COLUMNS = [
    'structure_id', 'receptor', 'ligand', 'g_protein', 'predictor',
    'other_components', 'experimental_structure_url',
    'rmsd_total', 'rmsd_ligands_receptor_aligned', 'rmsd_proteins_receptor_aligned',
    'rmsd_receptor', 'rmsd_interface_receptor_aligned', 'rmsd_interface_interface_aligned',
    'binding_energy_experimental', 'binding_energy_predicted',
]
RMSD_COLUMNS = [column for column in COLUMNS if column.startswith('rmsd_')]


def write_json(path, value):
    path = Path(path)
    path.write_text(json.dumps(value, indent=2, allow_nan=False, default=str), encoding='utf-8')


def write_dataset(rows, directory):
    directory = Path(directory)
    write_json(directory / 'dataset.json', rows)
    with (directory / 'dataset.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow(dict(row, other_components=json.dumps(row['other_components'], ensure_ascii=False)))


def other_component_names(case):
    """List remaining components in the reference, including those omitted from prediction."""
    described_proteins = {case.spec.receptor_chain, *case.spec.gprotein_chains}
    names = [protein.description for chain, protein in case.reference.proteins.items()
             if chain not in described_proteins]
    names.extend(ligand.name or ligand.ccd for key, ligand in case.reference.ligands.items()
                 if key not in case.spec.ligand_ids)
    if case.reference.water_present:
        names.append('water')
    return list(dict.fromkeys(names))


def result_rows(case, predictions, experimental_energy):
    """One Experiment row, then one row per predictor: (name, metrics, predicted_energy)."""
    common = {
        'structure_id': case.job_name,
        'receptor': case.spec.receptor_name or case.reference.proteins[case.spec.receptor_chain].description,
        'ligand': '; '.join(case.reference.ligands[key].ccd for key in case.spec.ligand_ids) or None,
        'g_protein': '; '.join(case.reference.proteins[chain].description for chain in case.spec.gprotein_chains) or None,
        'other_components': other_component_names(case),
        'experimental_structure_url': f'https://www.rcsb.org/structure/{case.reference.entry_id}',
        'binding_energy_experimental': experimental_energy,
    }
    experimental = dict(common, predictor='Experiment', binding_energy_predicted=None,
                        **{column: 0.0 for column in RMSD_COLUMNS})
    predicted = [dict(common, predictor=name, binding_energy_predicted=energy, **metrics)
                 for name, metrics, energy in predictions]
    return [experimental, *predicted]


DEFINITIONS = {
    'rmsd_total': 'Independent global fit of receptor/G-protein backbone and selected ligand heavy atoms.',
    'rmsd_receptor': 'Natural receptor residue backbone after optimal receptor alignment.',
    'receptor_atoms': 'Every receptor-based value (RMSDs, receptor fit, PRODIGY) uses natural '
                      'receptor residues only: UniProt-mapped, no tags, fusions, or mutations.',
    'rmsd_ligands_receptor_aligned': 'Ligand heavy atoms after receptor fit; no ligand refit.',
    'rmsd_proteins_receptor_aligned': 'G-protein backbone after receptor fit; no G-protein refit.',
    'rmsd_interface_receptor_aligned': 'Receptor backbone at the batch G-protein interface residues '
                                       'after a fit on natural receptor residues.',
    'rmsd_interface_interface_aligned': 'Receptor backbone at the batch G-protein interface residues '
                                        'after a fit on those interface residues.',
    'interface': 'Natural receptor residues (UniProt numbering) with a heavy atom within '
                 'interface_cutoff of the G protein in >= interface_consensus of the batch\'s '
                 'G-protein-bound experimental structures. Interface atoms without coordinates '
                 'count as perfectly aligned (zero deviation, kept in the denominator).',
    'affinity': 'PRODIGY estimate on matching resolved receptor/G-protein heavy atoms; excludes other molecules.',
    'experimental_rmsd': 'All experimental RMSD columns are set to zero by definition.',
    'nulls': 'JSON null / empty CSV field means molecule or predicted energy is not applicable.',
}


def check_predictors(predictors):
    predictors = list(predictors) if isinstance(predictors, (list, tuple)) else [predictors]
    names = [predictor.name for predictor in predictors]
    if not predictors or len(set(names)) != len(names):
        raise ValueError('Provide one or more predictors with distinct names.')
    return predictors, names


def check_settings(settings: PipelineSettings):
    if settings.num_recycles < 1 or settings.num_diffusion_samples < 1:
        raise ValueError('Recycles and diffusion samples must be positive.')
    if settings.max_templates < 0:
        raise ValueError('max_templates must be 0 (no templates) or positive.')


def receptor_accessions_for(cases, references):
    """Receptor UniProt accessions per case; every receptor chain must map to UniProt."""
    receptor_accessions, case_accessions = set(), []
    for spec, data in zip(cases, references, strict=True):
        accessions = spec.receptor_accessions or data.proteins[spec.receptor_chain].accessions
        if not accessions:
            raise ValueError(f'{spec.structure}: set receptor_accessions to the receptor UniProt ID.')
        if not spec.receptor_accessions and len(accessions) > 1:
            raise ValueError(f'{spec.structure}: multiple UniProt IDs in the receptor construct; '
                             'set receptor_accessions to identify the receptor itself.')
        if not natural_positions(data.proteins[spec.receptor_chain], accessions):
            raise ValueError(f'{spec.structure}: the receptor chain has no UniProt residue mapping '
                             f'for {sorted(accessions)}. Use the deposited mmCIF file.')
        receptor_accessions.update(accessions)
        case_accessions.append(tuple(sorted(accessions)))
    return receptor_accessions, case_accessions


def define_batch_interfaces(cases, references, case_accessions, settings, interface_dir):
    """Receptor batches: all cases of one receptor. One G-protein interface per batch."""
    batches = {}
    for spec, data, key in zip(cases, references, case_accessions, strict=True):
        batches.setdefault(key, ([], []))
        batches[key][0].append(spec)
        batches[key][1].append(data)
    interfaces, batch_manifest = {}, []
    interface_dir = Path(interface_dir)
    interface_dir.mkdir(parents=True, exist_ok=True)
    for key, (batch_cases, batch_references) in batches.items():
        definition = define_interface(batch_cases, batch_references, key,
                                      settings.interface_cutoff, settings.interface_consensus)
        interfaces[key] = definition
        path = interface_dir / f'{"_".join(key)}.json'
        write_json(path, definition)
        batch_manifest.append({'receptor_accessions': list(key), 'cases': [str(s.structure) for s in batch_cases],
                               'interface_file': str(path),
                               'interface_sha256': definition['sha256'] if definition else None,
                               'interface_residues': definition['residues'] if definition else None})
        print(f'Receptor batch {"/".join(key)}: {len(batch_cases)} case(s); G-protein interface: '
              + (f'{len(definition["residues"])} residues from {len(definition["structures"])} bound structure(s).'
                 if definition else 'none (no G-protein-bound structure).'), flush=True)
    return interfaces, batch_manifest


def template_exclusions(settings, references, receptor_accessions, template_search=None):
    """Template search with all receptor entries excluded, or (None, set()) without templates."""
    if settings.max_templates == 0:
        print('Templates disabled (max_templates=0): no template search; AF3 and Boltz get no templates.',
              flush=True)
        return None, set()
    excluded = {data.entry_id.upper() for data in references} | {x.upper() for x in settings.excluded_template_ids}
    for data in references:
        if not re.fullmatch(r'[0-9][A-Z0-9]{3}|PDB_[A-Z0-9]{8}', data.entry_id):
            raise ValueError(f'{data.path}: a deposited PDB entry ID is required to exclude this reference from templates.')
    search = template_search or PdbTemplateSearch(settings.cache_dir / 'templates', excluded,
                                                 settings.max_templates, settings.max_template_date)
    receptor_entries = search.exclude_receptor_entries(receptor_accessions)
    missing_reference_ids = {data.entry_id for data in references} - receptor_entries
    if missing_reference_ids:
        raise ValueError('The receptor UniProt lookup did not include these experimental entries: '
                         f'{sorted(missing_reference_ids)}. Check receptor_accessions before prediction.')
    excluded.update(receptor_entries)
    print(f'Excluded {len(receptor_entries)} PDB entries containing receptor(s) '
          f'{", ".join(sorted(receptor_accessions))}.', flush=True)
    return search, excluded


def build_manifest(settings, names, excluded, receptor_accessions, cases, batch_manifest, **extra):
    versions = {}
    for package in ('gemmi', 'biopython', 'numpy', 'prodigy-prot', 'alphafold3-open'):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    revision = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True)
    return {'settings': asdict(settings), 'predictors': names,
            'repository_commit': revision.stdout.strip() if revision.returncode == 0 else None,
            'package_versions': versions,
            'templates': 'enabled' if settings.max_templates > 0 else 'disabled (max_templates=0)',
            'excluded_template_ids': sorted(excluded),
            'excluded_receptor_accessions': sorted(receptor_accessions),
            'cases': [asdict(case) for case in cases],
            'receptor_batches': batch_manifest,
            'units': {'rmsd': 'angstrom', 'binding_energy': 'kcal/mol'},
            'definitions': DEFINITIONS, **extra}


def write_case_inputs(case, case_dir):
    """Copy the experimental file and record chain mappings and templates for one case."""
    spec = case.spec
    shutil.copyfile(spec.structure, case_dir / f'experimental{Path(spec.structure).suffix}')
    write_json(case_dir / 'input_audit.json', {
        'source_sha256': hashlib.sha256(Path(spec.structure).read_bytes()).hexdigest(),
        'protein_chain_map': case.protein_map, 'ligand_chain_map': case.ligand_map,
        'templates': case.template_audit,
        'excluded_protein_chains': sorted(set(case.reference.proteins) - set(case.protein_map)),
        'excluded_molecules': sorted(set(case.reference.ligands) - set(case.ligand_map)),
    })


def score_case(case, accessions, definition, predicted_structures, settings, affinity):
    """Dataset rows for one case from each predictor's selected structure.

    `predicted_structures` is a list of (predictor name, structure path, predictor folder).
    """
    predictions, experimental_energy, reference_affinity = [], None, None
    for name, structure, predictor_dir in predicted_structures:
        predicted = load_structure(structure)
        metrics, metric_audit = measure(case, predicted, settings.backbone_atoms, receptor_accessions=accessions)
        if definition is None:
            metrics.update(rmsd_interface_receptor_aligned=None, rmsd_interface_interface_aligned=None)
            metric_audit['interface'] = 'No G-protein-bound structure in the receptor batch.'
        else:
            interface_metrics, metric_audit['interface'] = interface_rmsds(
                case, predicted, definition, accessions, settings.backbone_atoms)
            metrics.update(interface_metrics)
        write_json(predictor_dir / 'rmsd_audit.json', metric_audit)
        predicted_energy = None
        if case.spec.gprotein_chains:
            ref_path, pred_path, receptor, partners, count = write_affinity_pair(
                case, predicted, predictor_dir / 'prodigy', accessions)
            # The experimental input holds every resolved reference atom, so it is the
            # same for all predictors; score it once.
            if reference_affinity is None:
                reference_affinity = affinity.estimate(ref_path, receptor, partners)
                experimental_energy = reference_affinity['ba_val']
            predicted_affinity = affinity.estimate(pred_path, receptor, partners)
            predicted_energy = predicted_affinity['ba_val']
            write_json(predictor_dir / 'prodigy' / 'scores.json', {
                'experimental': reference_affinity, 'predicted': predicted_affinity,
                'matched_heavy_atoms': count,
            })
        predictions.append((name, metrics, predicted_energy))
    return result_rows(case, predictions, experimental_energy)


def run_pipeline(cases, predictors, settings: PipelineSettings, affinity=None, template_search=None):
    """Predict and score all cases in one process (the Colab notebook path).

    Stops on errors and preserves completed cases. No fabricated scores or substitute models.
    `predictors` is one predictor or a sequence of predictors; each case runs all of them.
    """
    cases = list(cases)
    if not cases:
        raise ValueError('Choose at least one experimental structure.')
    predictors, names = check_predictors(predictors)
    check_settings(settings)
    output = Path(settings.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'run_manifest.json').exists():
        raise FileExistsError(f'{output} already contains a run. Use a new output_dir.')
    references = [load_structure(case.structure) for case in cases]
    receptor_accessions, case_accessions = receptor_accessions_for(cases, references)
    # Interfaces are fixed here, before prediction.
    interfaces, batch_manifest = define_batch_interfaces(cases, references, case_accessions, settings,
                                                         output / 'receptor_interfaces')
    search, excluded = template_exclusions(settings, references, receptor_accessions, template_search)
    affinity = affinity or ProdigyAffinity(settings.temperature_c)
    write_json(output / 'run_manifest.json',
               build_manifest(settings, names, excluded, receptor_accessions, cases, batch_manifest))
    rows, seen = [], set()
    for number, (spec, accessions) in enumerate(zip(cases, case_accessions, strict=True), 1):
        case_dir = None
        try:
            print(f'[{number}/{len(cases)}] Preparing {spec.structure}', flush=True)
            case = prepare_case(spec, settings, search)
            if case.job_name in seen:
                raise ValueError('Duplicate case ID. Set distinct case_id values for different selections.')
            seen.add(case.job_name)
            case_dir = output / case.job_name
            case_dir.mkdir(exist_ok=False)
            write_case_inputs(case, case_dir)
            structures = []
            for predictor in predictors:
                predictor_dir = case_dir / predictor.name
                prediction = predictor.predict(case, predictor_dir)
                structures.append((predictor.name, prediction.structure, predictor_dir))
            case_rows = score_case(case, accessions, interfaces[accessions], structures, settings, affinity)
            write_json(case_dir / 'datapoints.json', case_rows)
            rows.extend(case_rows)
            write_dataset(rows, output)
        except Exception as error:
            write_json(output / 'error.json', {'structure': str(spec.structure), 'case_directory': case_dir,
                                              'type': type(error).__name__, 'message': str(error)})
            raise
    return rows
