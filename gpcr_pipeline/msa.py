"""Collect MSAs from the ColabFold server ahead of prediction, for AF3 and Boltz.

AF3 (the class fork) and Boltz send the same two requests per structure: an unpaired
search (mode "env": UniRef plus environmental databases) and, for more than one distinct
protein chain, a paired search (mode "pairgreedy-env"). This module sends them once and
stores the result per case as AF3-style A3M text:

    msas/<case id>.json = {"chains": {"A": {"sequence": ..., "unpairedMsa": ..., "pairedMsa": ...}}}

AF3 receives these strings exactly as its own MSA step would build them. Boltz receives
the same alignments converted with Boltz's own rules (boltz_csv), as Boltz would convert
its own server result. Unlike the fork's client, waiting is reported and bounded.
"""

import hashlib
import io
import json
from pathlib import Path
import random
import tarfile
import time

import requests

HOST = 'https://api.colabfold.com'
USER_AGENT = 'cs279-gpcr-pipeline/1.0'
# Boltz 2.2.1 limits (boltz.data.const).
BOLTZ_MAX_MSA_SEQS = 16384
BOLTZ_MAX_PAIRED_SEQS = 8192


class ColabFoldClient:
    """ColabFold MSA API client with visible status and a time limit per request."""

    def __init__(self, host=HOST, timeout_hours=3.0, log=print, session=None):
        self.host = host.rstrip('/')
        self.timeout = timeout_hours * 3600
        self.log = log
        self.session = session or requests.Session()
        self.headers = {'User-Agent': USER_AGENT}

    def _submit(self, query, mode, endpoint):
        for attempt in range(6):
            try:
                return self.session.post(f'{self.host}/{endpoint}', data={'q': query, 'mode': mode},
                                         timeout=30, headers=self.headers).json()
            except Exception as error:  # noqa: BLE001
                self.log(f'  submit error ({attempt + 1}/6): {error}')
                time.sleep(10)
        raise RuntimeError('ColabFold submit failed 6 times.')

    def query(self, sequences, pairing=False, label=''):
        """Return one A3M string per input sequence (same parsing as the AF3 fork)."""
        endpoint, mode = ('ticket/pair', 'pairgreedy-env') if pairing else ('ticket/msa', 'env')
        seen, unique = {}, []
        for sequence in sequences:
            if sequence not in seen:
                seen[sequence] = 101 + len(unique)
                unique.append(sequence)
        query = ''.join(f'>{101 + i}\n{s}\n' for i, s in enumerate(unique))
        kind = 'paired' if pairing else 'unpaired'
        start = time.monotonic()

        def elapsed():
            return f'{(time.monotonic() - start) / 60:.1f} min'

        out, wait = self._submit(query, mode, endpoint), 10
        while out.get('status') in ('UNKNOWN', 'RATELIMIT'):
            if time.monotonic() - start > self.timeout:
                raise TimeoutError(f'{label} {kind}: still {out.get("status")} after {elapsed()}.')
            self.log(f'  {label} {kind}: server says {out.get("status")}; retrying in {wait}s ({elapsed()})')
            time.sleep(wait)
            wait = min(wait * 2, 300)
            out = self._submit(query, mode, endpoint)
        if out.get('status') == 'ERROR':
            raise RuntimeError(f'{label} {kind}: server returned ERROR (check the sequences).')
        if out.get('status') == 'MAINTENANCE':
            raise RuntimeError('ColabFold server is under maintenance; try later.')
        job, last = out['id'], None
        while out.get('status') in ('UNKNOWN', 'RUNNING', 'PENDING'):
            if time.monotonic() - start > self.timeout:
                raise TimeoutError(f'{label} {kind}: still {out.get("status")} after {elapsed()}.')
            if out.get('status') != last:
                self.log(f'  {label} {kind}: {out.get("status")} ({elapsed()})')
                last = out.get('status')
            time.sleep(5 + random.randint(0, 5))
            try:
                out = self.session.get(f'{self.host}/ticket/{job}', timeout=30, headers=self.headers).json()
            except Exception as error:  # noqa: BLE001
                self.log(f'  {label} {kind}: poll error {error}')
        if out.get('status') != 'COMPLETE':
            raise RuntimeError(f'{label} {kind}: job ended with status {out.get("status")}.')
        for attempt in range(6):
            try:
                response = self.session.get(f'{self.host}/result/download/{job}', timeout=120,
                                            headers=self.headers)
                response.raise_for_status()
                break
            except Exception as error:  # noqa: BLE001
                self.log(f'  {label} {kind}: download error ({attempt + 1}/6): {error}')
                time.sleep(10)
        else:
            raise RuntimeError(f'{label} {kind}: result download failed 6 times.')
        self.log(f'  {label} {kind}: COMPLETE ({elapsed()})')
        return parse_result(response.content, pairing, [seen[s] for s in sequences])


def parse_result(archive_bytes, pairing, m_ids):
    """Split a ColabFold result archive into one A3M per query (AF3 fork's parsing)."""
    names = ['pair.a3m'] if pairing else ['uniref.a3m', 'bfd.mgnify30.metaeuk30.smag30.a3m']
    blocks = {}
    with tarfile.open(fileobj=io.BytesIO(archive_bytes)) as archive:
        members = {Path(member.name).name: member for member in archive.getmembers()}
        for name in names:
            if name not in members:
                continue
            text = archive.extractfile(members[name]).read().decode()
            for raw in text.split('\x00'):
                raw = raw.strip()
                if not raw:
                    continue
                lines = (raw + '\n').splitlines(keepends=True)
                if not lines[0].startswith('>'):
                    continue
                try:
                    m = int(lines[0].strip()[1:])
                except ValueError:
                    continue
                if m not in blocks:
                    blocks[m] = list(lines)
                else:
                    blocks[m].extend(lines[2:])  # Skip the header and query of later files.
    return [''.join(blocks.get(m, [])) for m in m_ids]


def _key(*parts):
    return hashlib.sha256('\n'.join(parts).encode()).hexdigest()[:32]


def case_msas(chains, client, cache_dir: Path, label=''):
    """MSAs for one case. chains = [(chain id, sequence)] in AF3 input order.

    Unpaired results are cached per sequence; paired results per ordered set of distinct
    sequences. Returns the msas/<case>.json content.
    """
    cache_dir = Path(cache_dir)
    (cache_dir / 'unpaired').mkdir(parents=True, exist_ok=True)
    (cache_dir / 'paired').mkdir(parents=True, exist_ok=True)
    unique = list(dict.fromkeys(sequence for _, sequence in chains))
    unpaired = {}
    missing = [s for s in unique if not (cache_dir / 'unpaired' / f'{_key(s)}.a3m').exists()]
    if missing:
        for sequence, a3m in zip(missing, client.query(missing, pairing=False, label=label)):
            (cache_dir / 'unpaired' / f'{_key(sequence)}.a3m').write_text(a3m)
    for sequence in unique:
        unpaired[sequence] = (cache_dir / 'unpaired' / f'{_key(sequence)}.a3m').read_text()
    paired = {sequence: '' for sequence in unique}
    if len(unique) > 1:
        path = cache_dir / 'paired' / f'{_key(*unique)}.json'
        if not path.exists():
            path.write_text(json.dumps(dict(zip(unique, client.query(unique, pairing=True, label=label)))))
        paired = json.loads(path.read_text())
    for sequence in unique:
        if sum(line.startswith('>') for line in unpaired[sequence].splitlines()) <= 1:
            raise RuntimeError(f'{label}: no MSA hits for a chain; not saved.')
    return {'chains': {chain: {'sequence': sequence, 'unpairedMsa': unpaired[sequence],
                               'pairedMsa': paired[sequence]} for chain, sequence in chains},
            'source': f'{HOST} (unpaired mode env, paired mode pairgreedy-env)'}


def attach_msas(fold_input: dict, msas: dict) -> None:
    """Put collected MSAs into an AF3 fold input (in place); sequences must match."""
    for item in fold_input['sequences']:
        if 'protein' not in item:
            continue
        chain = item['protein']
        stored = msas['chains'].get(chain['id'])
        if stored is None or stored['sequence'] != chain['sequence']:
            raise ValueError(f'Collected MSA does not match chain {chain["id"]}; collect MSAs again for this case.')
        chain['unpairedMsa'] = stored['unpairedMsa']
        chain['pairedMsa'] = stored['pairedMsa']


def boltz_csv(paired_a3m: str, unpaired_a3m: str) -> str:
    """Boltz's own conversion of server A3Ms to its CSV (boltz.main.compute_msa, Boltz 2.2.1)."""
    paired = paired_a3m.strip().splitlines()[1::2][:BOLTZ_MAX_PAIRED_SEQS]
    keys = [index for index, sequence in enumerate(paired) if sequence != '-' * len(sequence)]
    paired = [sequence for sequence in paired if sequence != '-' * len(sequence)]
    unpaired = unpaired_a3m.strip().splitlines()[1::2][:BOLTZ_MAX_MSA_SEQS - len(paired)]
    if paired:
        unpaired = unpaired[1:]  # The query is already the first paired row.
    rows = ['key,sequence'] + [f'{key},{sequence}' for key, sequence in
                               zip(keys + [-1] * len(unpaired), paired + unpaired)]
    return '\n'.join(rows)
