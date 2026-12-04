"""Run the pipeline on a RunPod pod from your PC with one command and download the results.

Run this on your own computer, from the project folder. Use the pod's "SSH over exposed
TCP" address from the RunPod console (Connect -> SSH): host and port.

    python scripts/runpod.py run 8J19.cif 9WIJ.cif --host 203.0.113.5 --port 22055
    python scripts/runpod.py run structures/*.cif --host ... --port ... --boltz-model boltz2
    python scripts/runpod.py fetch run_20261130_120000 --host ... --port ...

`run` uploads the structures, starts the run on the pod in the background (it keeps
running if your PC disconnects), shows its progress, and downloads <run>_results.zip into
--out when it is done. On a fresh pod it first clones the code and builds the Python
environments on the container disk (about 15-20 minutes, once per pod); weights, caches,
inputs, and results stay on the persistent volume (/workspace), which may be a network
volume without chmod support. `fetch` reconnects to a run, waits for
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
from farmshare import msa_files, report, structure_files, zip_name  # noqa: E402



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
    results = pod_paths(args)['results']
    run_dir = f'{results}/{run_name}'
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
    scp(args, [remote(args, f'{results}/{name}')], str(destination))
    report(destination)
    print('\nRemember to stop the pod in the RunPod console when you are done (it bills while running).')


REPOSITORY = 'https://github.com/LeontevKirill/CS279_project.git'


def pod_paths(args):
    """Code and environments on the container disk; weights, caches, inputs, results on the volume."""
    return {'project': f'{args.env_root}/CS279_project', 'env': f'{args.env_root}/cs279-env',
            'data': f'{args.remote_root}/cs279', 'inputs': f'{args.remote_root}/CS279_inputs',
            'results': f'{args.remote_root}/CS279_results'}


def command_run(args, prepare_args):
    paths = pod_paths(args)
    files = structure_files(args.structures)
    msas = msa_files(args.msas)
    run_name = args.name or datetime.now(timezone.utc).strftime('run_%Y%m%d_%H%M%S')
    inputs = f'{paths["inputs"]}/{run_name}'
    run_dir = f'{paths["results"]}/{run_name}'
    print(f'Run name: {run_name}  ({len(files)} structure(s)). To reconnect later:\n'
          f'  python scripts/runpod.py fetch {run_name} --host {args.host} --port {args.port}\n', flush=True)
    if ssh(args, f'mkdir -p {inputs} {paths["results"]}'):
        raise SystemExit('Could not connect to the pod or create folders on it.')
    scp(args, [str(path) for path in files], remote(args, f'{inputs}/'))
    if msas:
        if ssh(args, f'mkdir -p {inputs}/msas'):
            raise SystemExit('Could not create the MSA folder on the pod.')
        scp(args, [str(path) for path in msas], remote(args, f'{inputs}/msas/'))
        prepare_args = [*prepare_args, '--msa-dir', f'{inputs}/msas']
    options = ' '.join(shlex.quote(argument) for argument in prepare_args)
    project, env, data = paths['project'], paths['env'], paths['data']
    # Runs detached on the pod: get the code, set up environments if this container has none
    # (a fresh pod), then the whole run. Weights already on the volume are not downloaded again.
    script = (
        'set -euo pipefail; '
        f'[ -d {project}/.git ] || git clone -q {REPOSITORY} {project}; '
        f'cd {project}; git pull --ff-only -q || echo "warning: git pull failed; using the current code"; '
        f'if [ ! -x {env}/af3_env/bin/python ] || [ ! -f {env}/boltz_env/setup_complete.json ] '
        f'|| [ ! -f {env}/af3_runtime/setup_complete.json ] || [ ! -d {env}/boltz-cache/mols ]; then '
        f'echo "$(date +%H:%M:%S)  Setting up environments on this pod (first run, about 15-20 minutes; '
        f'log: {run_dir}.setup.log)"; '
        f'PROJECT_DIR={project} DATA_DIR={data} ENV_DIR={env} REQUIRE_GPU=1 '
        f'bash scripts/setup_environment.sh > {run_dir}.setup.log 2>&1; '
        'echo "$(date +%H:%M:%S)  Setup finished"; fi; '
        f'source {env}/af3_env/bin/activate; '
        f'exec python scripts/run_local.py --inputs {inputs} --run-dir {run_dir} '
        f'--data-dir {data} --env-dir {env} {options}')
    start = (f'nohup setsid bash -c {shlex.quote(script)} > {run_dir}.log 2>&1 < /dev/null & '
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
                         help='Persistent volume on the pod for weights, caches, inputs, and results '
                              '(default /workspace).')
        sub.add_argument('--env-root', default='/root',
                         help='Normal (container) disk on the pod for the code and Python environments '
                              '(default /root; rebuilt automatically on a fresh pod).')
        sub.add_argument('--key', default=None, help='SSH private key file (default: ssh\'s default key).')
        sub.add_argument('--out', default='results', help='Local folder for the downloaded zip (default: results).')
        sub.add_argument('--full', action='store_true', help='Download the full archive with all model outputs.')
        if name == 'run':
            sub.add_argument('structures', nargs='+', help='Structure files (.cif, .mmcif, .pdb); wildcards allowed.')
            sub.add_argument('--name', default=None, help='Run name (default: run_<UTC timestamp>); '
                             'an existing name resumes that run.')
            sub.add_argument('--msas', default=None, help='Folder of MSAs from scripts/collect_msas.py to use.')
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
