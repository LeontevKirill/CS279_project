"""Run the GPCR prediction pipeline from the command line, e.g. in a FarmShare Slurm job.

Does the same as the Colab notebook: drafts the cases, runs AF3 and Boltz, computes
RMSDs, interface RMSDs, and PRODIGY, and writes the dataset. At the end the selected
predicted structures are also copied to <output>/structures/, and the whole run is
zipped next to the output folder for download.

Example:
    python scripts/run_pipeline.py --inputs inputs/ --data-dir /scratch/users/$USER/cs279
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

from gpcr_pipeline import CaseSpec, PipelineSettings, inspect_files
from gpcr_pipeline.inputs import draft_gpr84_cases
from gpcr_pipeline.pipeline import run_pipeline

STRUCTURE_SUFFIXES = {'.cif', '.mmcif', '.pdb', '.ent'}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--inputs', type=Path, nargs='+', required=True,
                        help='Experimental structure files, or folders containing them.')
    parser.add_argument('--data-dir', type=Path, required=True,
                        help='Folder with af3_runtime/, af3_weights/, boltz_env/ and caches (from farmshare/setup.sbatch).')
    parser.add_argument('--output', type=Path, default=None,
                        help='New results folder. Default: ~/CS279_results/run_<UTC timestamp>.')
    parser.add_argument('--predictors', nargs='+', choices=['af3', 'boltz'], default=['af3', 'boltz'])
    parser.add_argument('--seeds', type=int, nargs='+', default=[1])
    parser.add_argument('--recycles', type=int, default=10)
    parser.add_argument('--samples', type=int, default=2, help='Diffusion samples per seed (both predictors).')
    parser.add_argument('--max-templates', type=int, default=0, help='0 = no templates.')
    parser.add_argument('--boltz-model', choices=['boltz1', 'boltz2'], default='boltz1')
    parser.add_argument('--include-auxiliary', action='store_true',
                        help='Keep stabilizing antibodies and other extra proteins in the GPR84 draft.')
    parser.add_argument('--cases-json', type=Path, default=None,
                        help='Explicit cases instead of the GPR84 draft: a JSON list of CaseSpec fields.')
    return parser.parse_args()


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
        return draft_gpr84_cases(files, include_auxiliary=args.include_auxiliary)
    cases = []
    for entry in json.loads(args.cases_json.read_text()):
        fields = {key: tuple(value) if isinstance(value, list) else value for key, value in entry.items()}
        fields['structure'] = Path(fields['structure']).resolve()
        cases.append(CaseSpec(**fields))
    return cases


def collect_structures(output: Path):
    """Copy each predictor's selected model to <output>/structures/<case>_<predictor>.cif."""
    destination = output / 'structures'
    destination.mkdir(exist_ok=True)
    for model in sorted(output.glob('*/*/selected/model.cif')):
        case, predictor = model.parts[-4], model.parts[-3]
        shutil.copy2(model, destination / f'{case}_{predictor}.cif')
    for experimental in sorted(output.glob('*/experimental.*')):
        shutil.copy2(experimental, destination / f'{experimental.parent.name}_experimental{experimental.suffix}')
    return destination


def main():
    args = parse_args()
    files = structure_files(args.inputs)
    data_dir = args.data_dir.resolve()
    output = (args.output or Path.home() / 'CS279_results' /
              datetime.now(timezone.utc).strftime('run_%Y%m%d_%H%M%S')).resolve()
    settings = PipelineSettings(
        output_dir=output,
        cache_dir=data_dir / 'cache',
        seeds=tuple(args.seeds),
        num_recycles=args.recycles,
        num_diffusion_samples=args.samples,
        max_templates=args.max_templates,
        boltz_model=args.boltz_model,
    )
    inspect_files(files)
    cases = load_cases(args, files)
    for index, case in enumerate(cases):
        print(index, case, flush=True)

    predictors = []
    if 'af3' in args.predictors:
        from gpcr_pipeline.af3 import AlphaFold3
        predictors.append(AlphaFold3(data_dir / 'af3_runtime', data_dir / 'af3_weights', settings))
    if 'boltz' in args.predictors:
        from gpcr_pipeline.boltz import Boltz
        predictors.append(Boltz(data_dir / 'boltz_env', settings))

    run_pipeline(cases, predictors, settings)
    structures = collect_structures(output)
    archive = shutil.make_archive(str(output), 'zip', root_dir=output.parent, base_dir=output.name)
    print('Dataset:', output / 'dataset.csv')
    print('Predicted structures:', structures)
    print('Results archive:', archive)


if __name__ == '__main__':
    main()
