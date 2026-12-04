"""Run a whole batch on one machine with one or more GPUs (e.g. a RunPod pod), without Slurm.

    python scripts/run_local.py --inputs /workspace/CS279_inputs/run1 \\
        --run-dir /workspace/CS279_results/run1 --data-dir /workspace/cs279 [prepare options]

Steps: `run_pipeline.py prepare` (unless the run folder already has run_config.json, in
which case the run resumes), then every prediction task (one structure with one
predictor) with one task per GPU at a time, then `run_pipeline.py analyze`, which writes
the dataset, structures/, and the zips. Finished tasks are skipped on a resumed run.
Each task's output goes to <run>/logs/task_<n>.log. At the end <run>.done is written,
which scripts/runpod.py waits for. Options not listed here go to `prepare`.
"""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time

SCRIPT = Path(__file__).resolve().parent / 'run_pipeline.py'


def log(message):
    print(f'{datetime.now():%H:%M:%S}  {message}', flush=True)


def visible_gpus(requested):
    if requested:
        return [gpu.strip() for gpu in requested.split(',') if gpu.strip()]
    output = subprocess.run(['nvidia-smi', '--query-gpu=index', '--format=csv,noheader'],
                            check=True, capture_output=True, text=True).stdout
    gpus = [line.strip() for line in output.splitlines() if line.strip()]
    if not gpus:
        raise SystemExit('No GPU found.')
    return gpus


def run_tasks(run_dir: Path, data_dir: Path, tasks, gpus, env_dir: Path | None = None):
    """Run each task on the next free GPU. Returns {task: return code}."""
    pending = queue.Queue()
    for task in tasks:
        pending.put(task)
    results, lock = {}, threading.Lock()
    logs = run_dir / 'logs'
    logs.mkdir(exist_ok=True)
    total = len(tasks)

    def worker(gpu):
        while True:
            try:
                task = pending.get_nowait()
            except queue.Empty:
                return
            label = f'task {task["task"]} ({task["case"]} with {task["predictor"]})'
            log(f'{label} started on GPU {gpu}')
            start = time.monotonic()
            with (logs / f'task_{task["task"]}.log').open('w') as handle:
                code = subprocess.run(
                    [sys.executable, str(SCRIPT), 'predict', '--run-dir', str(run_dir),
                     '--data-dir', str(data_dir), '--index', str(task['task']),
                     *(['--env-dir', str(env_dir)] if env_dir else [])],
                    stdout=handle, stderr=subprocess.STDOUT,
                    env={**os.environ, 'CUDA_VISIBLE_DEVICES': gpu}).returncode
            minutes = (time.monotonic() - start) / 60
            with lock:
                results[task['task']] = code
                failed = sum(1 for value in results.values() if value)
                state = 'finished' if code == 0 else f'FAILED (exit {code}; see logs/task_{task["task"]}.log)'
                log(f'{label} {state} after {minutes:.1f} min; {len(results)} of {total} done, {failed} failed')

    threads = [threading.Thread(target=worker, args=(gpu,)) for gpu in gpus]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--env-dir', type=Path, default=None,
                        help='Folder with the environments (default: --data-dir).')
    parser.add_argument('--gpus', default=None, help='Comma-separated GPU indices (default: all).')
    args, prepare_options = parser.parse_known_args()
    run_dir, data_dir = args.run_dir.resolve(), args.data_dir.resolve()
    done_marker = run_dir.with_name(run_dir.name + '.done')
    done_marker.unlink(missing_ok=True)

    if (run_dir / 'run_config.json').exists():
        log(f'Resuming {run_dir}: finished tasks are skipped.')
    else:
        subprocess.run([sys.executable, str(SCRIPT), 'prepare', '--inputs', str(args.inputs),
                        '--run-dir', str(run_dir), '--data-dir', str(data_dir), *prepare_options], check=True)
    tasks = json.loads((run_dir / 'run_config.json').read_text())['tasks']
    gpus = visible_gpus(args.gpus)
    log(f'{len(tasks)} task(s) on {len(gpus)} GPU(s): {", ".join(gpus)}')
    results = run_tasks(run_dir, data_dir, tasks, gpus, args.env_dir.resolve() if args.env_dir else None)
    failed = sorted(task for task, code in results.items() if code)

    log('Analysis')
    analysis = subprocess.run([sys.executable, str(SCRIPT), 'analyze', '--run-dir', str(run_dir)])
    status = {'finished': datetime.now().isoformat(), 'tasks': len(tasks), 'failed_tasks': failed,
              'analysis_exit_code': analysis.returncode}
    done_marker.write_text(json.dumps(status, indent=2))
    if failed:
        log(f'Failed tasks: {",".join(map(str, failed))}. Rerun the same command to retry them '
            '(finished tasks are skipped).')
    log(f'Done: {done_marker}')
    sys.exit(1 if analysis.returncode else 0)


if __name__ == '__main__':
    main()
