"""Download the benchmark structures (deposited mmCIF files) from the RCSB PDB.

    python scripts/download_structures.py                       # benchmark/gpcr_benchmark.csv
    python scripts/download_structures.py --out benchmark/structures

Reads the pdb_id column of the list, downloads https://files.rcsb.org/download/<ID>.cif
into --out, and skips files that are already there. Uses requests, whose certificate
bundle (certifi) works on Windows Pythons where urllib cannot verify the RCSB certificate.
"""

import argparse
import csv
from pathlib import Path
import time

import requests

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--list', type=Path, default=ROOT / 'benchmark' / 'gpcr_benchmark.csv')
    parser.add_argument('--out', type=Path, default=ROOT / 'benchmark' / 'structures')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with args.list.open(newline='') as handle:
        ids = list(dict.fromkeys(row['pdb_id'].strip().upper() for row in csv.DictReader(handle) if row['pdb_id'].strip()))
    failed = []
    for number, pdb_id in enumerate(ids, 1):
        target = args.out / f'{pdb_id}.cif'
        if target.exists() and target.stat().st_size > 0:
            print(f'[{number}/{len(ids)}] {pdb_id}: already downloaded')
            continue
        partial = target.with_suffix('.part')
        for attempt in range(3):
            try:
                response = requests.get(f'https://files.rcsb.org/download/{pdb_id}.cif', timeout=120)
                response.raise_for_status()
                partial.write_bytes(response.content)
                partial.replace(target)
                print(f'[{number}/{len(ids)}] {pdb_id}: downloaded ({target.stat().st_size // 1024} KB)')
                break
            except Exception as error:  # noqa: BLE001
                if attempt == 2:
                    failed.append(pdb_id)
                    print(f'[{number}/{len(ids)}] {pdb_id}: FAILED ({error})')
                time.sleep(3)
    print(f'{len(ids) - len(failed)} of {len(ids)} structures in {args.out}'
          + (f'; failed: {", ".join(failed)} (run again to retry)' if failed else ''))


if __name__ == '__main__':
    main()
