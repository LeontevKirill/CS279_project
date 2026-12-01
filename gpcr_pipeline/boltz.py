"""Run Boltz (Boltz-1 or Boltz-2) on the same prepared case as AF3 and rank its outputs."""

import csv
import json
import math
from pathlib import Path
import re
import shutil
import subprocess

from .af3 import run_logged
from .models import PipelineSettings, Prediction
from .msa import boltz_csv

# Boltz prints these and still exits with status 0: an unreadable input, or a GPU
# out-of-memory error during prediction (the example is skipped).
# ("Number of failed examples: N" is not a marker: Boltz prints it with N = 0 on success too;
# a run without predictions is caught when no ranked prediction is found.)
BOLTZ_FAILURE_MARKERS = ('Failed to process', 'ran out of memory')

BOLTZ_VERSION = '2.2.1'
SAMPLING_STEPS = 200  # Same as AF3's fixed diffusion step count.


def boltz_input(fold_input: dict, template_dir: Path, msa_paths: dict[str, Path] | None = None,
                templates_per_chain: int | None = None) -> dict:
    """Translate the AF3 input into the Boltz input schema with the same chains and templates.

    Boltz-2 treats each template file as a separate complex-wide template and processes
    all of them at once, so memory grows with the total number of files. Only the first
    `templates_per_chain` AF3 templates of each chain (the highest-ranked search hits)
    are passed; None passes all of them.
    """
    if templates_per_chain is not None and templates_per_chain < 1:
        raise ValueError('templates_per_chain must be positive or None.')
    template_dir = Path(template_dir)
    template_dir.mkdir(parents=True, exist_ok=True)
    sequences, templates = [], []
    msa_dir = template_dir.parent / 'msa_input'
    for item in fold_input['sequences']:
        if 'protein' in item:
            chain = item['protein']
            entry = {'id': chain['id'], 'sequence': chain['sequence']}
            if msa_paths is not None:
                entry['msa'] = str(msa_paths[chain['id']])
            elif chain.get('unpairedMsa') is not None:
                # MSAs collected ahead of time: Boltz's own conversion of the same server result.
                msa_dir.mkdir(exist_ok=True)
                path = msa_dir / f'{chain["id"]}.csv'
                path.write_text(boltz_csv(chain.get('pairedMsa') or '', chain['unpairedMsa']))
                entry['msa'] = str(path)
            if chain.get('modifications'):
                entry['modifications'] = [{'position': m['ptmPosition'], 'ccd': m['ptmType']}
                                          for m in chain['modifications']]
            sequences.append({'protein': entry})
            for number, template in enumerate((chain.get('templates') or [])[:templates_per_chain], 1):
                # Boltz uses the file stem as the template ID, so stems must be unique.
                path = template_dir / f'{chain["id"]}_{number}.cif'
                path.write_text(template['mmcif'], encoding='utf-8')
                templates.append({'cif': str(path), 'chain_id': chain['id']})
        elif 'ligand' in item:
            ligand = item['ligand']
            if len(ligand['ccdCodes']) != 1:
                raise ValueError(f'Boltz supports single-component CCD ligands only: {ligand["id"]}')
            sequences.append({'ligand': {'id': ligand['id'], 'ccd': ligand['ccdCodes'][0]}})
        else:
            raise ValueError(f'Unsupported AF3 input entity for Boltz: {sorted(item)}')
    result = {'version': 1, 'sequences': sequences}
    if templates:
        result['templates'] = templates
    return result


def _query_sequence(path: Path) -> str:
    with path.open(newline='') as handle:
        first = next(csv.DictReader(handle))
    return re.sub(r'[^A-Z]', '', first['sequence'])


def reuse_msas(first_run: Path, fold_input: dict) -> dict[str, Path]:
    """Map each protein chain to the MSA Boltz generated in the first seed's run."""
    files = sorted(Path(first_run).glob('boltz_results_*/msa/*.csv'))
    by_sequence = {}
    for path in files:
        by_sequence.setdefault(_query_sequence(path), path)
    result = {}
    for item in fold_input['sequences']:
        if 'protein' in item:
            chain = item['protein']
            if chain['sequence'] not in by_sequence:
                raise FileNotFoundError(f'No Boltz MSA found for chain {chain["id"]} in {first_run}.')
            result[chain['id']] = by_sequence[chain['sequence']]
    return result


def select_boltz_prediction(seed_dirs: dict[int, Path], job_name: str) -> Prediction:
    candidates = []
    for seed, directory in seed_dirs.items():
        predictions = Path(directory) / f'boltz_results_{job_name}' / 'predictions' / job_name
        for summary_path in predictions.glob(f'confidence_{job_name}_model_*.json'):
            sample = int(summary_path.stem.rsplit('_', 1)[1])
            summary = json.loads(summary_path.read_text())
            score = float(summary['confidence_score'])
            if not math.isfinite(score):
                raise ValueError('Boltz produced a non-finite confidence score.')
            candidates.append((score, seed, sample, predictions / f'{job_name}_model_{sample}.cif', summary))
    if not candidates:
        raise ValueError('Boltz produced no ranked predictions.')
    # Same rule as AF3: highest model confidence, then lowest seed and sample. Reference RMSD is never used.
    score, seed, sample, structure, summary = min(candidates, key=lambda c: (-c[0], c[1], c[2]))
    if not structure.exists():
        raise FileNotFoundError(f'The highest-ranked Boltz prediction is missing: {structure}')
    return Prediction(structure, score, seed, sample, summary)


MODEL_NAMES = {'boltz1': 'Boltz-1', 'boltz2': 'Boltz-2'}


class Boltz:
    """Boltz predictor; `settings.boltz_model` selects Boltz-1 or Boltz-2 from the same package."""

    def __init__(self, environment_dir: Path, settings: PipelineSettings, cache_dir: Path | None = None):
        """cache_dir: Boltz's weights and CCD data (default: settings.cache_dir / 'boltz')."""
        if settings.boltz_model not in MODEL_NAMES:
            raise ValueError(f'boltz_model must be one of {sorted(MODEL_NAMES)}.')
        self.executable = Path(environment_dir).resolve() / 'bin' / 'boltz'
        self.settings = settings
        self.cache_dir = Path(cache_dir).resolve() if cache_dir else settings.cache_dir.resolve() / 'boltz'
        self.name = MODEL_NAMES[settings.boltz_model]

    def _compute_capability(self) -> float:
        result = subprocess.run(['nvidia-smi', '--query-gpu=compute_cap', '--format=csv,noheader'],
                                check=True, capture_output=True, text=True)
        return min(float(line) for line in result.stdout.splitlines() if line.strip())

    def options(self, compute_capability: float) -> list[str]:
        settings = self.settings
        if settings.boltz_msa_rows < 1:
            raise ValueError('boltz_msa_rows must be positive.')
        options = ['--model', settings.boltz_model, '--cache', str(self.cache_dir),
                   '--recycling_steps', str(settings.num_recycles),
                   '--sampling_steps', str(SAMPLING_STEPS),
                   '--diffusion_samples', str(settings.num_diffusion_samples),
                   # Like AF3 (num_msa=1024): a new random subset of MSA rows on every trunk pass.
                   '--subsample_msa', '--num_subsampled_msa', str(settings.boltz_msa_rows),
                   '--output_format', 'mmcif']
        # cuEquivariance kernels have optimized versions for A100 (8.0) and H100-class (9.0+) GPUs.
        # Elsewhere (T4 7.5, L4 8.9) they fall back to a generic kernel, and kernels also turn off
        # Boltz's own chunking of triangle attention; 8J19 then ran out of memory on an L4.
        # --no_kernels restores Boltz's chunked computation: same results, lower peak memory, slower.
        if not (compute_capability == 8.0 or compute_capability >= 9.0):
            options.append('--no_kernels')
        return options

    def predict(self, case, output_dir: Path) -> Prediction:
        if not self.executable.exists():
            raise FileNotFoundError('Run the Boltz installation cell first.')
        output_dir = Path(output_dir).resolve()
        if output_dir.exists() and any(output_dir.iterdir()):
            raise FileExistsError(f'{output_dir} exists. Select a new results folder for another run.')
        output_dir.mkdir(parents=True, exist_ok=True)
        options = self.options(self._compute_capability())
        seed_dirs, msa_paths = {}, None
        for seed in self.settings.seeds:
            seed_dir = output_dir / f'seed-{seed}'
            input_path = seed_dir / f'{case.job_name}.yaml'
            seed_dir.mkdir()
            # YAML is a superset of JSON; no YAML writer is needed in the AF3 environment.
            input_path.write_text(json.dumps(
                boltz_input(case.fold_input, seed_dir / 'templates', msa_paths,
                            self.settings.boltz_templates_per_chain), indent=2), encoding='utf-8')
            command = [str(self.executable), 'predict', str(input_path), '--out_dir', str(seed_dir),
                       '--seed', str(seed), *options]
            collected = all(item['protein'].get('unpairedMsa') is not None
                            for item in case.fold_input['sequences'] if 'protein' in item)
            if msa_paths is None and not collected:
                command.append('--use_msa_server')
            run_logged(command, seed_dir / 'boltz.log', failure_markers=BOLTZ_FAILURE_MARKERS)
            seed_dirs[seed] = seed_dir
            if msa_paths is None and not collected:
                msa_paths = reuse_msas(seed_dir, case.fold_input)
        return self.finalize(output_dir, case.job_name)

    def finalize(self, output_dir: Path, job_name: str) -> Prediction:
        """Select the best finished sample and copy it to selected/. Needs no GPU.

        Also recovers a run whose Boltz predictions finished but whose selection step did not.
        """
        output_dir = Path(output_dir).resolve()
        seed_dirs = {seed: output_dir / f'seed-{seed}' for seed in self.settings.seeds}
        selected = select_boltz_prediction(seed_dirs, job_name)
        selected_dir = output_dir / 'selected'
        selected_dir.mkdir(exist_ok=True)
        destination = selected_dir / 'model.cif'
        shutil.copyfile(selected.structure, destination)
        (selected_dir / 'summary_confidences.json').write_text(json.dumps(selected.summary, indent=2))
        (selected_dir / 'selection.json').write_text(json.dumps({
            'criterion': f'maximum {self.name} confidence_score', 'ranking_score': selected.ranking_score,
            'seed': selected.seed, 'sample': selected.sample, 'original_path': str(selected.structure),
            'boltz_version': BOLTZ_VERSION, 'msa_source': 'Boltz ColabFold server query (first seed)'},
            indent=2))
        selected.structure = destination
        return selected


# Earlier notebook cells construct Boltz2(...); it is the same class.
Boltz2 = Boltz
