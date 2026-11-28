from pathlib import Path

import gemmi
import numpy as np
import pytest


def write_structure(path: Path, ligand=True, partner=True, rotation=None, translation=None,
                    ligand_shift=None, partner_shift=None, uniprot=True, mutation_at=None):
    rotation = np.eye(3) if rotation is None else np.asarray(rotation)
    translation = np.zeros(3) if translation is None else np.asarray(translation)
    structure = gemmi.Structure()
    structure.name = '9XYZ'
    model = gemmi.Model('1')
    for index in range(2 if partner else 1):
        chain_id = chr(65 + index)
        entity = gemmi.Entity(str(index + 1))
        entity.entity_type = gemmi.EntityType.Polymer
        entity.polymer_type = gemmi.PolymerType.PeptideL
        entity.full_sequence = ['ALA', 'SER', 'GLY', 'LYS']
        entity.subchains = [chain_id]
        structure.entities.append(entity)
        chain = gemmi.Chain(chain_id)
        # Position 2 is unresolved but remains in the sequence.
        for position in (1, 3, 4):
            residue = gemmi.Residue()
            residue.name = entity.full_sequence[position - 1]
            residue.seqid = gemmi.SeqId(position + 100, ' ')
            residue.label_seq = position
            residue.entity_id = str(index + 1)
            residue.entity_type = gemmi.EntityType.Polymer
            residue.subchain = chain_id
            for atom_index, atom_name in enumerate(('N', 'CA', 'C', 'O')):
                xyz = np.array([position * 2.0, atom_index * 0.8 + index * 4.0,
                                position % 2 + atom_index % 2 * 0.3])
                if index and partner_shift is not None:
                    xyz += partner_shift
                atom = gemmi.Atom()
                atom.name = atom_name
                atom.element = gemmi.Element(atom_name[0])
                atom.pos = gemmi.Position(*(xyz @ rotation + translation))
                atom.occ = 1
                residue.add_atom(atom)
            chain.add_residue(residue)
        model.add_chain(chain)
    if ligand:
        entity = gemmi.Entity('3')
        entity.entity_type = gemmi.EntityType.NonPolymer
        entity.subchains = ['C']
        structure.entities.append(entity)
        chain = gemmi.Chain('L')
        residue = gemmi.Residue()
        residue.name = 'LIG'
        residue.seqid = gemmi.SeqId(401, ' ')
        residue.subchain, residue.entity_id = 'C', '3'
        residue.entity_type = gemmi.EntityType.NonPolymer
        for index, name in enumerate(('C1', 'C2', 'O1')):
            xyz = np.array([3.0 + index, 1.0, 2.0 + index % 2])
            if ligand_shift is not None:
                xyz += ligand_shift
            atom = gemmi.Atom()
            atom.name, atom.element = name, gemmi.Element(name[0])
            atom.pos = gemmi.Position(*(xyz @ rotation + translation))
            atom.occ = 1
            residue.add_atom(atom)
        chain.add_residue(residue)
        model.add_chain(chain)
    structure.add_model(model)
    document = structure.make_mmcif_document()
    document.sole_block().set_mmcif_category('_pdbx_audit_revision_history.', {
        'ordinal': ['1', '2'], 'data_content_type': ['Structure model', 'Structure model'],
        'major_revision': ['1', '1'], 'minor_revision': ['0', '1'],
        'revision_date': ['2023-01-18', '2024-02-21'],
    })
    if uniprot:
        # Receptor positions 1-4 are UniProt P12345 residues 11-14; the partner is Q99999 1-4.
        entities = ['1', '2'] if partner else ['1']
        block = document.sole_block()
        block.set_mmcif_category('_struct_ref.', {
            'id': entities, 'db_name': ['UNP'] * len(entities), 'entity_id': entities,
            'db_code': ['REC_HUMAN', 'GP_HUMAN'][:len(entities)],
            'pdbx_db_accession': ['P12345', 'Q99999'][:len(entities)]})
        block.set_mmcif_category('_struct_ref_seq.', {
            'align_id': entities, 'ref_id': entities, 'seq_align_beg': ['1'] * len(entities),
            'seq_align_end': ['4'] * len(entities), 'pdbx_db_accession': ['P12345', 'Q99999'][:len(entities)],
            'db_align_beg': ['11', '1'][:len(entities)], 'db_align_end': ['14', '4'][:len(entities)]})
        if mutation_at is not None:
            block.set_mmcif_category('_struct_ref_seq_dif.', {
                'align_id': ['1'], 'mon_id': ['ALA'], 'seq_num': [str(mutation_at)],
                'pdbx_seq_db_accession_code': ['P12345'], 'db_mon_id': ['TRP'],
                'details': ['engineered mutation']})
    document.write_file(str(path))
    return path


@pytest.fixture
def structure_factory(tmp_path):
    def create(filename, **kwargs):
        return write_structure(tmp_path / filename, **kwargs)
    return create
