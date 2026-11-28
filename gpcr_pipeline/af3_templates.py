"""Use AF3 itself to parse, extract, serialize, and validate templates."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class Af3TemplateChain:
    structure: Any
    entry_id: str
    chain_id: str
    sequence: str
    resolved_indices: set[int]
    release_date: str

    def to_input(self, query_length, query_indices, template_indices):
        from alphafold3 import structure
        from alphafold3.constants import mmcif_names
        from alphafold3.data import templates

        mmcif = self.structure.to_mmcif()
        # Validate the serialized template, not only the in-memory structure.
        parsed = structure.from_mmcif(mmcif, fix_mse_residues=True, fix_arginines=True,
                                     include_bonds=False, include_water=False, include_other=True)
        features = templates.get_polymer_features(
            chain=parsed, chain_poly_type=mmcif_names.PROTEIN_CHAIN,
            query_sequence_length=query_length,
            query_to_hit_mapping=dict(zip(query_indices, template_indices, strict=True)),
        )
        if not np.isfinite(features['template_all_atom_positions']).all():
            raise ValueError(f'Template {self.entry_id}:{self.chain_id} has non-finite coordinates.')
        if not np.any(features['template_all_atom_masks']):
            raise ValueError(f'Template {self.entry_id}:{self.chain_id} has no mapped atom coordinates.')
        return {'mmcif': mmcif, 'queryIndices': query_indices, 'templateIndices': template_indices}


class Af3TemplateReader:
    def read(self, path: Path, entity_id: str) -> Af3TemplateChain | None:
        from alphafold3 import structure
        from alphafold3.constants import atom_types, mmcif_names

        source = structure.from_mmcif(
            Path(path).read_text(encoding='utf-8'), fix_mse_residues=True, fix_arginines=True,
            include_bonds=False, include_water=False, include_other=True,
        )
        entity = source.filter(chain_entity_id=entity_id, chain_type=mmcif_names.PROTEIN_CHAIN)
        if not entity.chains:
            return None
        chain = max((entity.filter(chain_id=identifier) for identifier in entity.chains),
                    key=lambda value: value.present_residues.size)
        if chain.release_date is None:
            raise ValueError(f'Template source {source.name} has no release-date metadata.')
        identifier = chain.chains[0]
        sequence = chain.chain_single_letter_sequence(include_missing_residues=True)[identifier]
        arrays = chain.to_res_arrays(include_missing_residues=True, atom_order=atom_types.ATOM37_ORDER)
        resolved = set(np.flatnonzero(arrays.atom_mask.any(axis=-1)).tolist())
        return Af3TemplateChain(chain, source.name.upper(), identifier, sequence, resolved,
                                chain.release_date.isoformat())
