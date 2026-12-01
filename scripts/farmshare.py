"""Run the pipeline on FarmShare from your PC with one command and download the results.

Run this on your own computer (Windows PowerShell, macOS, or Linux), from the project folder:

    python scripts/farmshare.py run 8J19.cif 9WIJ.cif --user sunetid
    python scripts/farmshare.py run inputs/*.cif --user sunetid --boltz-model boltz2
    python scripts/farmshare.py fetch run_20261129_120000 --user sunetid

`run` uploads the structures, prepares and submits the FarmShare jobs (one GPU job per
structure, then the analysis job), waits until the analysis finishes, and downloads
<run>_results.zip (dataset table and predicted structures) into --out. Options it does
not know, such as --boltz-model or --samples, are passed to `run_pipeline.py prepare`.

Everything goes through one SSH connection, so you sign in (SUNet password and Duo)
once. Keep the window open while it waits. If the connection drops, the jobs keep
running on FarmShare; `fetch <run name>` waits for them and downloads the zip later.
If sign-in prompts do not work in your terminal, add --scp: upload, run, and download
then use three separate connections (three sign-ins).

Needs only Python and the OpenSSH client (built into Windows 10/11, macOS, and Linux).
"""

import argparse
from datetime import datetime, timezone
import glob
import io
from pathlib import Path
import shlex
import subprocess
import tarfile
import zipfile

HOST = 'login.farmshare.stanford.edu'
SSH_OPTIONS = ['-o', 'ServerAliveInterval=60', '-o', 'ServerAliveCountMax=30']


STRUCTURE_SUFFIXES = {'.cif', '.mmcif', '.pdb', '.ent'}


def structure_files(patterns):
    """Files, wildcards, or folders (every .cif/.mmcif/.pdb/.ent file directly inside)."""
    files = []
    for pattern in patterns:
        matches = glob.glob(pattern)  # PowerShell and cmd do not expand wildcards.
        for match in (matches or [pattern]):
            path = Path(match)
            if path.is_dir():
                files.extend(sorted(p for p in path.iterdir() if p.suffix.lower() in STRUCTURE_SUFFIXES))
            else:
                files.append(path)
    if not files:
        raise SystemExit('No structure files found.')
    missing = [str(path) for path in files if not path.is_file()]
    if missing:
        raise SystemExit(f'Structure files not found: {", ".join(missing)}')
    names = [path.name for path in files]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise SystemExit(f'Several files share a name: {", ".join(duplicates)}')
    return files


def msa_files(folder):
    """Collected MSA files (scripts/collect_msas.py) to upload with the structures."""
    if folder is None:
        return []
    files = sorted(Path(folder).glob('*.json'))
    if not files:
        raise SystemExit(f'No collected MSA files (*.json) in {folder}.')
    return files


def tar_bytes(files, msas=()):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode='w') as archive:
        for path in files:
            archive.add(path, arcname=path.name)
        for path in msas:
            archive.add(path, arcname=f'msas/{path.name}')
    return buffer.getvalue()


def remote_dirs(run_name):
    return f'"$HOME/CS279_inputs/{run_name}"', f'"$HOME/CS279_results/{run_name}"'


def submit_commands(args, run_name, prepare_args):
    """Remote shell commands that run submit.sh and wait for the analysis; output goes to stderr."""
    inputs, run_dir = remote_dirs(run_name)
    options = ' '.join(shlex.quote(argument) for argument in prepare_args)
    return (f'cd {shlex.quote(args.remote_project)} && '
            '{ git pull --ff-only -q || echo "warning: git pull failed; using the current code"; '
            f'INPUT_DIR={inputs} RUN_DIR={run_dir} WAIT=1 bash farmshare/submit.sh {options}; }} 1>&2')


def zip_name(run_name, full):
    return f'{run_name}.zip' if full else f'{run_name}_results.zip'


def ssh(args, command, stdin_bytes=None, stdout=None):
    process = subprocess.Popen(['ssh', *SSH_OPTIONS, f'{args.user}@{HOST}', command],
                               stdin=subprocess.PIPE if stdin_bytes is not None else None,
                               stdout=stdout)
    if stdin_bytes is not None:
        process.stdin.write(stdin_bytes)
        process.stdin.close()
    return process.wait()


def save_stream(args, command, destination, stdin_bytes=None):
    """Run a remote command whose standard output is the zip; save it to destination."""
    partial = destination.with_name(destination.name + '.part')
    with partial.open('wb') as handle:
        code = ssh(args, command, stdin_bytes, stdout=handle)
    if code != 0 or not zipfile.is_zipfile(partial):
        partial.unlink(missing_ok=True)
        raise SystemExit(f'FarmShare command failed (exit status {code}); no results were downloaded.')
    partial.replace(destination)
    return destination


def scp(args, sources, target):
    code = subprocess.run(['scp', *SSH_OPTIONS, *sources, target]).returncode
    if code != 0:
        raise SystemExit(f'scp failed (exit status {code}).')


def report(path):
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
    structures = [name for name in names if '/structures/' in name and not name.endswith('/')]
    print(f'\nDownloaded {path}')
    print(f'  {len(structures)} structure files; dataset.csv {"included" if any(n.endswith("dataset.csv") for n in names) else "missing"}')


def command_run(args, prepare_args):
    files = structure_files(args.structures)
    msas = msa_files(args.msas)
    run_name = args.name or datetime.now(timezone.utc).strftime('run_%Y%m%d_%H%M%S')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    destination = out / zip_name(run_name, args.full)
    inputs, _ = remote_dirs(run_name)
    print(f'Run name: {run_name}  ({len(files)} structure(s)). If the connection drops, use:\n'
          f'  python scripts/farmshare.py fetch {run_name} --user {args.user}\n', flush=True)
    results = f'"$HOME/CS279_results/{zip_name(run_name, args.full)}"'
    finish = (f'test -f {results} || {{ echo "No results zip; see ~/CS279_results/{run_name}/run_manifest.json '
              f'and ~/{args.remote_project}/logs/." 1>&2; exit 1; }}')
    if args.scp:
        code = ssh(args, f'mkdir -p {inputs}')
        if code:
            raise SystemExit('Could not create the input folder on FarmShare.')
        scp(args, [str(path) for path in files], f'{args.user}@{HOST}:CS279_inputs/{run_name}/')
        if msas:
            ssh(args, f'mkdir -p {inputs[:-1]}/msas"')
            scp(args, [str(path) for path in msas], f'{args.user}@{HOST}:CS279_inputs/{run_name}/msas/')
        code = ssh(args, f'set -euo pipefail; {submit_commands(args, run_name, prepare_args)}; {finish}')
        if code:
            raise SystemExit(f'FarmShare run failed (exit status {code}).')
        scp(args, [f'{args.user}@{HOST}:CS279_results/{zip_name(run_name, args.full)}'], str(destination))
    else:
        data = tar_bytes(files, msas)
        # Read exactly len(data) bytes: Windows ssh may never signal end of input on a pipe.
        command = (f'set -euo pipefail; echo "Connected to FarmShare; receiving {len(files)} structure(s)" 1>&2; '
                   f'mkdir -p {inputs}; head -c {len(data)} | tar -xf - -C {inputs}; '
                   f'echo "Received {len(files)} structure(s) and {len(msas)} collected MSA file(s)" 1>&2; '
                   f'{submit_commands(args, run_name, prepare_args)}; {finish}; cat {results}')
        save_stream(args, command, destination, data)
    report(destination)


def command_fetch(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name = zip_name(args.run_name, args.full)
    remote = f'"$HOME/CS279_results/{name}"'
    wait = ('while [ ! -f ' + remote + ' ] && squeue -h -u "$USER" -n cs279-predict,cs279-analyze | grep -q .; do '
            'echo "$(date +%H:%M:%S)  waiting for FarmShare jobs: $(squeue -h -u "$USER" | wc -l) queued or running" 1>&2; '
            'sleep 120; done; ')
    check = (f'test -f {remote} || {{ echo "No {name} on FarmShare and no jobs running; '
             f'see ~/CS279_results/{args.run_name}/run_manifest.json and ~/CS279_project/logs/." 1>&2; exit 1; }}; ')
    if args.scp:
        code = ssh(args, wait + check)
        if code:
            raise SystemExit(f'FarmShare reported no results (exit status {code}).')
        destination = out / name
        scp(args, [f'{args.user}@{HOST}:CS279_results/{name}'], str(destination))
    else:
        destination = save_stream(args, wait + check + f'cat {remote}', out / name)
    report(destination)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('run', 'fetch'):
        sub = commands.add_parser(name)
        sub.add_argument('--user', required=True, help='Your SUNet ID.')
        sub.add_argument('--out', default='results', help='Local folder for the downloaded zip (default: results).')
        sub.add_argument('--full', action='store_true',
                         help='Download the full archive with all model outputs instead of the results zip.')
        sub.add_argument('--scp', action='store_true', help='Use separate connections (three sign-ins).')
        if name == 'run':
            sub.add_argument('--msas', default=None, help='Folder of MSAs from scripts/collect_msas.py to use.')
        if name == 'run':
            sub.add_argument('structures', nargs='+', help='Structure files (.cif, .mmcif, .pdb); wildcards allowed.')
            sub.add_argument('--name', default=None, help='Run name (default: run_<UTC timestamp>).')
            sub.add_argument('--remote-project', default='CS279_project',
                             help='Project folder on FarmShare, relative to your home (default: CS279_project).')
        else:
            sub.add_argument('run_name', help='Run name printed by `run`, e.g. run_20261129_120000.')
    return parser.parse_known_args()


def main():
    args, extra = parse_args()
    if args.command == 'run':
        command_run(args, extra)
    else:
        if extra:
            raise SystemExit(f'Unknown options for fetch: {" ".join(extra)}')
        command_fetch(args)


if __name__ == '__main__':
    main()
