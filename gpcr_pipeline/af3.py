"""Run the pinned AF3 fork with official AF3 weights and rank its outputs."""

import csv
import datetime
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

from .models import PipelineSettings, Prediction


def select_prediction(job_dir: Path, job_name: str) -> Prediction:
    with (job_dir / f'{job_name}_ranking_scores.csv').open(newline='') as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError('AF3 produced no ranked predictions.')
    if any(not math.isfinite(float(row['ranking_score'])) for row in rows):
        raise ValueError('AF3 produced a non-finite ranking score.')
    # Stable tie break by seed and sample. Reference RMSD is never used to select a model.
    best = min(rows, key=lambda row: (-float(row['ranking_score']), int(row['seed']), int(row['sample'])))
    seed, sample = int(best['seed']), int(best['sample'])
    folder = job_dir / f'seed-{seed}_sample-{sample}'
    prefix = f'{job_name}_seed-{seed}_sample-{sample}'
    cif = folder / f'{prefix}_model.cif'
    summary = folder / f'{prefix}_summary_confidences.json'
    if not cif.exists() or not summary.exists():
        raise FileNotFoundError(f'The highest-ranked prediction is incomplete: {folder}')
    return Prediction(cif, float(best['ranking_score']), seed, sample, json.loads(summary.read_text()))


class AlphaFold3:
    name = 'AF3'

    def __init__(self, runtime_dir: Path, weights_dir: Path, settings: PipelineSettings):
        self.runtime_dir = Path(runtime_dir).resolve()
        self.weights_dir = Path(weights_dir).resolve()
        self.settings = settings
        if settings.pair_transition_shard_size < 1:
            raise ValueError('Pair-transition shard size must be positive.')
        if settings.pair_attention_chunk_size < 1:
            raise ValueError('Pair-attention chunk size must be positive.')
        if not 0 < settings.gpu_memory_fraction <= 1:
            raise ValueError('GPU memory fraction must be in (0, 1].')

    @staticmethod
    def _compute_capability():
        result = subprocess.run(['nvidia-smi', '--query-gpu=compute_cap', '--format=csv,noheader'],
                                check=True, capture_output=True, text=True)
        return min(float(line) for line in result.stdout.splitlines() if line.strip())

    def attention_implementation(self, capability: float) -> str:
        """AF3 flash attention (triton) on A100 (8.0) and H100/H200 (9.x); plain XLA elsewhere."""
        choice = self.settings.af3_attention
        if choice not in ('auto', 'xla', 'triton'):
            raise ValueError("af3_attention must be 'auto', 'xla', or 'triton'.")
        if choice != 'auto':
            return choice
        return 'triton' if capability == 8.0 or 9.0 <= capability < 10.0 else 'xla'

    def _environment(self, capability):
        environment = os.environ.copy()
        flags = ['--xla_gpu_enable_triton_gemm=false']
        if capability < 8.0:
            flags.append('--xla_disable_hlo_passes=custom-kernel-fusion-rewriter')
        environment['XLA_FLAGS'] = ' '.join([environment.get('XLA_FLAGS', ''), *flags]).strip()
        # JAX preallocates 75% of GPU memory by default; AF3's official container uses 95%.
        environment['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'true'
        environment['XLA_CLIENT_MEM_FRACTION'] = str(self.settings.gpu_memory_fraction)
        return environment

    def predict(self, case, output_dir: Path) -> Prediction:
        script = self.runtime_dir / 'run_alphafold.py'
        if not script.exists() or not (self.weights_dir / 'af3.bin.zst').exists():
            raise FileNotFoundError('Run the AF3 installation cell first. Official AF3 weights are required.')
        capability = self._compute_capability()
        environment = self._environment(capability)
        attention = self.attention_implementation(capability)
        output_dir = Path(output_dir).resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        if (output_dir / case.job_name).exists():
            raise FileExistsError(f'{output_dir / case.job_name} exists. Select a new results folder for another run.')
        input_path = output_dir / 'input.json'
        input_path.write_text(json.dumps(case.fold_input, indent=2), encoding='utf-8')
        ready_path = output_dir / 'input_with_msas.json'
        self._run([sys.executable, '-m', 'gpcr_pipeline.af3_data', str(input_path), str(ready_path),
                   *([] if self.settings.max_templates > 0 else ['--no-templates'])],
                  output_dir / 'msa.log')
        command = [sys.executable, '-m', 'gpcr_pipeline.af3_runner',
                   f'--runner-path={script}',
                   f'--pair-transition-shard-size={self.settings.pair_transition_shard_size}',
                   f'--pair-attention-chunk-size={self.settings.pair_attention_chunk_size}',
                   f'--json_path={ready_path}',
                   f'--model_dir={self.weights_dir}', '--norun_data_pipeline',
                   f'--output_dir={output_dir}',
                   f'--cache_dir={self.settings.cache_dir.resolve() / "af3"}',
                   '--jax_backend=gpu',
                   f'--flash_attention_implementation={attention}',
                   f'--num_recycles={self.settings.num_recycles}',
                   f'--num_diffusion_samples={self.settings.num_diffusion_samples}',
                   f'--max_template_date={self.settings.max_template_date or datetime.date.today().isoformat()}',
                   '--compress_large_output_files=false']
        self._run(command, output_dir / 'inference.log', environment)
        selected = select_prediction(output_dir / case.job_name, case.job_name)
        selected_dir = output_dir / 'selected'
        selected_dir.mkdir()
        destination = selected_dir / 'model.cif'
        shutil.copyfile(selected.structure, destination)
        (selected_dir / 'summary_confidences.json').write_text(json.dumps(selected.summary, indent=2))
        (selected_dir / 'selection.json').write_text(json.dumps({
            'criterion': 'maximum AF3 ranking_score', 'ranking_score': selected.ranking_score,
            'seed': selected.seed, 'sample': selected.sample, 'original_path': str(selected.structure)}, indent=2))
        selected.structure = destination
        return selected

    @staticmethod
    def _run(command, log_path, environment=None):
        run_logged(command, log_path, environment)


def stop_process(process, grace_seconds=30):
    """Terminate a child process, then kill it if it does not exit in time."""
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=grace_seconds)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def run_logged(command, log_path, environment=None, failure_markers=()):
    """Run a predictor process, stream and save its output, and never leave it running.

    If the notebook cell is interrupted or anything else fails while waiting, the child
    process is stopped so it does not keep holding GPU memory. A line containing one of
    `failure_markers` is an error even when the process exits with status 0.
    """
    print(f'Running {command[1]}; log: {log_path}', flush=True)
    failures = []
    with Path(log_path).open('w', encoding='utf-8') as log:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, env=environment, bufsize=1)
        try:
            for line in process.stdout:
                print(line, end='', flush=True)
                log.write(line)
                log.flush()
                if any(marker in line for marker in failure_markers):
                    failures.append(line.strip())
            code = process.wait()
        except BaseException:
            stop_process(process)
            print(f'Stopped {command[0]} (process {process.pid}).', flush=True)
            raise
    if code:
        raise subprocess.CalledProcessError(code, command)
    if failures:
        raise RuntimeError(f'{Path(command[0]).name} reported a failure (see {log_path}): ' + ' | '.join(failures))
