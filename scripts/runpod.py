"""Run the pipeline on a RunPod pod from your PC with one command and download the results.

Run this on your own computer, from the project folder. Use the pod's "SSH over exposed
TCP" address from the RunPod console (Connect -> SSH): host and port.

    python scripts/runpod.py run 8J19.cif 9WIJ.cif --host 203.0.113.5 --port 22055
    python scripts/runpod.py run structures/*.cif --host ... --port ... --boltz-model boltz2
    python scripts/runpod.py fetch run_20261130_120000 --host ... --port ...

`run` uploads the structures, starts scripts/run_local.py on the pod in the background
(it keeps running if your PC disconnects), shows its progress, and downloads
<run>_results.zip into --out when it is done. `fetch` reconnects to a run, waits for
it, and downloads. Options it does not know (--boltz-model, --samples, --keep-ligand,
...) go to `prepare`. Sign-in uses your SSH key (--key, default: ssh's own default key);
no password or Duo.

The pod keeps billing until you stop it in the RunPod console. With a network volume at
/workspace, environments, weights, and results survive stopping the pod.
"""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import shlex
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from farmshare import report, structure_files, zip_name  # noqa: E402



def ssh_base(args):
    command = ['-p', str(args.port), '-o', 'ServerAliveInterval=60', '-o', 'ServerAliveCountMax=30',
               '-o', 'StrictHostKeyChecking=accept-new']
    if args.key:
        command += ['-i', args.key]
    return command


def ssh(args, remote_command):
    return subprocess.run(['ssh', *ssh_base(args), f'{args.user}@{args.host}', remote_command]).returncode


def scp(args, sources, target):
    options = ['-P' if item == '-p' else item for item in ssh_base(args)]
    code = subprocess.run(['scp', *options, *sources, target]).returncode
    if code:
        raise SystemExit(f'scp failed (exit status {code}).')


def remote(args, path):
    return f'{args.user}@{args.host}:{path}'


def wait_and_download(args, run_name):
    WORKSPACE = args.remote_root
    run_dir = f'{WORKSPACE}/CS279_results/{run_name}'
    log = f'{run_dir}.log'
    # Print new lines of the runner log until <run>.done appears; stop if the runner died.
    watch = (f'n=0; while true; do '
             f'if [ -f {log} ]; then t=$(wc -l < {log}); '
             f'if [ "$t" -gt "$n" ]; then sed -n "$((n+1)),${{t}}p" {log}; n=$t; fi; fi; '
             f'[ -f {run_dir}.done ] && break; '
             f'if ! kill -0 "$(cat {run_dir}.pid 2>/dev/null)" 2>/dev/null; then sleep 5; '
             f'[ -f {run_dir}.done ] && continue; '
             f'echo "The runner is not running and the run is not done; see {log}"; exit 1; fi; '
             f'sleep 30; done')
    print('Waiting for the run (Ctrl+C stops watching; the run continues on the pod).', flush=True)
    if ssh(args, watch):
        raise SystemExit(f'Run did not finish. Resume it with the same `run` command and --name {run_name}.')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name = zip_name(run_name, args.full)
    destination = out / name
    scp(args, [remote(args, f'{WORKSPACE}/CS279_results/{name}')], str(destination))
    report(destination)
    print('\nRemember to stop the pod in the RunPod console when you are done (it bills while running).')


def command_run(args, prepare_args):
    WORKSPACE = args.remote_root
    PROJECT, DATA = f'{WORKSPACE}/CS279_project', f'{WORKSPACE}/cs279'
    files = structure_files(args.structures)
    run_name = args.name or datetime.now(timezone.utc).strftime('run_%Y%m%d_%H%M%S')
    inputs = f'{WORKSPACE}/CS279_inputs/{run_name}'
    run_dir = f'{WORKSPACE}/CS279_results/{run_name}'
    print(f'Run name: {run_name}  ({len(files)} structure(s)). To reconnect later:\n'
          f'  python scripts/runpod.py fetch {run_name} --host {args.host} --port {args.port} '
          f'--remote-root {WORKSPACE}\n', flush=True)
    if ssh(args, f'mkdir -p {inputs} {WORKSPACE}/CS279_results'):
        raise SystemExit('Could not connect to the pod or create folders on it.')
    scp(args, [str(path) for path in files], remote(args, f'{inputs}/'))
    options = ' '.join(shlex.quote(argument) for argument in prepare_args)
    start = (f'cd {PROJECT} && {{ git pull --ff-only -q || echo "warning: git pull failed; using the current code"; }} && '
             f'source {DATA}/af3_env/bin/activate && '
             f'nohup setsid python scripts/run_local.py --inputs {inputs} --run-dir {run_dir} '
             f'--data-dir {DATA} {options} > {run_dir}.log 2>&1 < /dev/null & '
             f'echo $! > {run_dir}.pid; sleep 2; echo "Started on the pod; log: {run_dir}.log"')
    if ssh(args, start):
        raise SystemExit('Could not start the run on the pod.')
    wait_and_download(args, run_name)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('run', 'fetch'):
        sub = commands.add_parser(name)
        sub.add_argument('--host', required=True, help='Pod IP address (RunPod: Connect -> SSH over exposed TCP).')
        sub.add_argument('--port', type=int, required=True, help='Pod SSH port (exposed TCP port).')
        sub.add_argument('--user', default='root')
        sub.add_argument('--remote-root', default='/workspace',
                         help='Folder on the pod holding CS279_project, cs279, inputs, and results '
                              '(default /workspace; use /root if the volume does not allow chmod).')
        sub.add_argument('--key', default=None, help='SSH private key file (default: ssh\'s default key).')
        sub.add_argument('--out', default='results', help='Local folder for the downloaded zip (default: results).')
        sub.add_argument('--full', action='store_true', help='Download the full archive with all model outputs.')
        if name == 'run':
            sub.add_argument('structures', nargs='+', help='Structure files (.cif, .mmcif, .pdb); wildcards allowed.')
            sub.add_argument('--name', default=None, help='Run name (default: run_<UTC timestamp>); '
                             'an existing name resumes that run.')
        else:
            sub.add_argument('run_name')
    return parser.parse_known_args()


def main():
    args, extra = parse_args()
    if args.command == 'run':
        command_run(args, extra)
    else:
        if extra:
            raise SystemExit(f'Unknown options for fetch: {" ".join(extra)}')
        wait_and_download(args, args.run_name)


if __name__ == '__main__':
    main()
