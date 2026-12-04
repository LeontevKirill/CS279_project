"""Collect MSAs for many structures ahead of time, e.g. overnight on your PC.

    python scripts/collect_msas.py path\\to\\structures --out msas
    python scripts/collect_msas.py 8J19.cif 9WIJ.cif --out msas --workers 3

Drafts the cases exactly like `prepare` (same receptor, G-protein, ligand, and auxiliary
choices; pass the same --include-auxiliary / --keep-ligand / --cases-json options you
will use for the run), queries the ColabFold server once per structure (unpaired and
paired), and writes msas/<case id>.json. Structures that already have a file are
skipped, so the script can be stopped and started again. Sequences shared between
structures (e.g. the same G protein) are searched once and reused (msas/.cache).

Then upload the folder with the run: `farmshare.py run ... --msas msas` or
`runpod.py run ... --msas msas`. AF3 and Boltz use these MSAs instead of the server.
Needs the pipeline's Python dependencies on the PC: `python -m pip install -e .`
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import json
from pathlib import Path
import sys
import threading

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gpcr_pipeline import CaseSpec, PipelineSettings  # noqa: E402
from gpcr_pipeline.drafting import draft_cases, print_draft  # noqa: E402
from gpcr_pipeline.inputs import prepare_case  # noqa: E402
from gpcr_pipeline.msa import ColabFoldClient, case_msas  # noqa: E402

SUFFIXES = {'.cif', '.mmcif', '.pdb', '.ent'}
_print_lock = threading.Lock()


def log(message):
    with _print_lock:
        print(f'{datetime.now():%H:%M:%S}  {message}', flush=True)


def structure_files(items):
    files = []
    for item in items:
        path = Path(item)
        if path.is_dir():
            files.extend(sorted(p for p in path.iterdir() if p.suffix.lower() in SUFFIXES))
        else:
            files.extend(sorted(Path().glob(item)) if any(c in item for c in '*?[') else [path])
    missing = [str(p) for p in files if not p.is_file()]
    if missing or not files:
        raise SystemExit(f'Structure files not found: {", ".join(missing) or "none"}')
    return [p.resolve() for p in files]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('structures', nargs='+', help='Structure files or folders; wildcards allowed.')
    parser.add_argument('--out', type=Path, default=Path('msas'))
    parser.add_argument('--workers', type=int, default=3, help='Structures queried at once (default 3).')
    parser.add_argument('--timeout-hours', type=float, default=3.0, help='Give up one request after this long.')
    parser.add_argument('--include-auxiliary', action='store_true')
    parser.add_argument('--keep-ligand', nargs='+', default=[], metavar='CCD')
    parser.add_argument('--cases-json', type=Path, default=None)
    args = parser.parse_args()

    files = structure_files(args.structures)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.cases_json:
        cases = [CaseSpec(**{k: tuple(v) if isinstance(v, list) else v for k, v in entry.items()}
                          | {'structure': Path(entry['structure']).resolve()})
                 for entry in json.loads(args.cases_json.read_text())]
    else:
        cases, skipped = draft_cases(files, include_auxiliary=args.include_auxiliary,
                                     cache_dir=args.out / '.cache', keep_ccd=args.keep_ligand)
        print_draft(cases, skipped)
    settings = PipelineSettings()
    todo = []
    for spec in cases:
        case = prepare_case(spec, settings, None)
        target = args.out / f'{case.job_name}.json'
        if target.exists():
            log(f'{case.job_name}: already collected, skipped')
            continue
        chains = [(item['protein']['id'], item['protein']['sequence'])
                  for item in case.fold_input['sequences'] if 'protein' in item]
        todo.append((case.job_name, chains, target))
    log(f'{len(todo)} structure(s) to collect, {args.workers} at a time')

    client = ColabFoldClient(timeout_hours=args.timeout_hours, log=log)
    failed = []

    def collect(job_name, chains, target):
        msas = case_msas(chains, client, args.out / '.cache', label=job_name)
        partial = target.with_suffix('.partial')
        partial.write_text(json.dumps(msas))
        partial.replace(target)
        return job_name

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {pool.submit(collect, *item): item[0] for item in todo}
        for number, future in enumerate(as_completed(futures), 1):
            name = futures[future]
            try:
                future.result()
                log(f'[{number}/{len(todo)}] {name}: saved')
            except Exception as error:  # noqa: BLE001
                failed.append(name)
                log(f'[{number}/{len(todo)}] {name}: FAILED: {error}')
    log(f'Done: {len(todo) - len(failed)} collected, {len(failed)} failed'
        + (f' ({", ".join(failed)}); run the same command again to retry them' if failed else ''))
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
