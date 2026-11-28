"""Sequence-based PDB template search, with explicit benchmark exclusions."""

import hashlib
import json
from datetime import date
from pathlib import Path

from Bio.Align import PairwiseAligner, substitution_matrices
import requests

from .models import Protein
from .structures import load_structure, single_chain_cif


def sequence_mapping(query: str, template: str) -> tuple[list[int], list[int]]:
    aligner = PairwiseAligner(mode='global')
    aligner.substitution_matrix = substitution_matrices.load('BLOSUM62')
    aligner.open_gap_score = -10
    aligner.extend_gap_score = -0.5
    alignment = aligner.align(query, template)[0]
    query_indices, template_indices = [], []
    for query_block, template_block in zip(*alignment.aligned):
        query_indices.extend(range(*query_block))
        template_indices.extend(range(*template_block))
    return query_indices, template_indices


class PdbTemplateSearch:
    """Use RCSB sequence search and supply explicit single-chain AF3 templates."""

    def __init__(self, cache_dir: Path, excluded_ids: set[str], maximum: int = 4,
                 max_date: str | None = None, session=None):
        if maximum < 1:
            raise ValueError('At least one template is required for this pipeline.')
        self.cache = Path(cache_dir)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.excluded = {identifier.upper() for identifier in excluded_ids}
        self.maximum = maximum
        self.max_date = max_date
        self.session = session or requests.Session()

    def _search(self, sequence):
        nodes = [{
            'type': 'terminal', 'service': 'sequence',
            'parameters': {'evalue_cutoff': 0.001, 'identity_cutoff': 0.3,
                           'sequence_type': 'protein', 'value': sequence},
        }]
        if self.excluded:
            nodes.append({'type': 'terminal', 'service': 'text', 'parameters': {
                'attribute': 'rcsb_entry_container_identifiers.entry_id',
                'operator': 'in', 'value': sorted(self.excluded), 'negation': True}})
        if self.max_date:
            nodes.append({'type': 'terminal', 'service': 'text', 'parameters': {
                'attribute': 'rcsb_accession_info.initial_release_date',
                'operator': 'less_or_equal', 'value': self.max_date}})
        query = {'query': {'type': 'group', 'logical_operator': 'and', 'nodes': nodes},
                 'return_type': 'polymer_entity',
                 'request_options': {'paginate': {'start': 0, 'rows': 100},
                                     'results_content_type': ['experimental'],
                                     'sort': [{'sort_by': 'score', 'direction': 'desc'}]}}
        key = hashlib.sha256(json.dumps(query, sort_keys=True).encode()).hexdigest()
        cache = self.cache / f'search_{key}.json'
        if cache.exists():
            return json.loads(cache.read_text())
        response = self.session.post('https://search.rcsb.org/rcsbsearch/v2/query', json=query, timeout=90)
        if response.status_code == 204:
            result = []
        else:
            response.raise_for_status()
            result = response.json().get('result_set', [])
        cache.write_text(json.dumps(result, indent=2))
        return result

    def find(self, protein: Protein):
        templates, audit, used_entries = [], [], set()
        for hit in self._search(protein.sequence):
            entry, entity = hit['identifier'].rsplit('_', 1)
            entry = entry.upper()
            if entry in self.excluded or entry in used_entries:
                continue
            path = self.cache / f'{entry}.cif'
            if not path.exists():
                response = self.session.get(f'https://files.rcsb.org/download/{entry}.cif', timeout=90)
                response.raise_for_status()
                path.write_text(response.text, encoding='utf-8')
            structure = load_structure(path, entity_id=entity)
            if structure.entry_id in self.excluded:
                continue
            chains = [chain for chain in structure.proteins.values() if chain.entity_id == entity]
            if not chains:
                continue  # A search hit without a resolved protein chain cannot be a template.
            chain = max(chains, key=lambda value: len(value.residues))
            query_indices, template_indices = sequence_mapping(protein.sequence, chain.sequence)
            covered = sum(index + 1 in chain.residues for index in template_indices)
            if covered < 3 or covered / len(protein.sequence) < 0.3:
                continue
            revision_dates = structure.revision_history.get('revision_date', [])
            if not revision_dates or any(not value for value in revision_dates):
                raise ValueError(f'Template source {entry} has no complete revision-date metadata.')
            release_date = min(date.fromisoformat(value) for value in revision_dates).isoformat()
            templates.append({'mmcif': single_chain_cif(chain, entry, revision_history=structure.revision_history),
                              'queryIndices': query_indices, 'templateIndices': template_indices})
            audit.append({'pdb_id': entry, 'entity_id': entity, 'chain_id': chain.chain_id,
                          'release_date': release_date,
                          'resolved_query_coverage': covered / len(protein.sequence),
                          'source_sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
            used_entries.add(entry)
            if len(templates) == self.maximum:
                break
        if not templates:
            raise ValueError(f'No usable templates found for {protein.chain_id} ({protein.description}). '
                             'The run stopped; templates were not silently disabled.')
        return templates, audit
