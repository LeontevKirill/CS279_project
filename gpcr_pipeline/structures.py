"""Read coordinate files without losing full-sequence residue numbering."""

from pathlib import Path

import gemmi
import numpy as np

from .models import Atom, Ligand, Protein, StructureData


def _category_rows(block, prefix):
    category = block.get_mmcif_category(prefix)
    return [dict(zip(category, values)) for values in zip(*category.values())]


def _clean_sequence(text):
    return ''.join((text or '').split()).strip(';').upper()


def _gapped_pairs(block, entity_id, reference, begin, end, db_begin, db_end):
    """Residue pairs (entity position, UniProt position) for an alignment with gaps.

    The entity segment begin..end is aligned to the UniProt segment db_begin..db_end, taken
    from the deposited reference sequence (_struct_ref.pdbx_seq_one_letter_code, which starts
    at pdbx_align_begin). Only identical aligned residues are mapped. Returns [] when the file
    has no reference sequence.
    """
    entity_sequence = next((_clean_sequence(row.get('pdbx_seq_one_letter_code_can'))
                            for row in _category_rows(block, '_entity_poly.')
                            if row.get('entity_id') == entity_id), '')
    reference_sequence = _clean_sequence(reference.get('pdbx_seq_one_letter_code'))
    try:
        reference_start = int(reference.get('pdbx_align_begin'))
    except (TypeError, ValueError):
        return []
    query = entity_sequence[begin - 1:end]
    target = reference_sequence[db_begin - reference_start:db_end - reference_start + 1]
    if not query or not target or '?' in target:
        return []
    alignment = gemmi.align_string_sequences(list(query), list(target), [])
    pairs, position, db_position = [], begin, db_begin
    for a, b in zip(alignment.add_gaps(query, 1), alignment.add_gaps(target, 2)):
        if a != '-' and b != '-' and a == b:
            pairs.append((position, db_position))
        position += a != '-'
        db_position += b != '-'
    return pairs


def _uniprot_positions(block):
    """Map entity sequence positions to UniProt positions from the deposited alignment.

    Returns {entity_id: {label_seq_id: (accession, uniprot_position)}}. Positions the depositors
    list as differing from UniProt (engineered mutations, conflicts) are left out, so the map
    covers only natural receptor residues. Tags, linkers, and fusion proteins have no UniProt
    receptor position or map to another accession.
    """
    references = {row['id']: row for row in _category_rows(block, '_struct_ref.')
                  if row.get('db_name') == 'UNP'}
    result, alignments = {}, {}
    for row in _category_rows(block, '_struct_ref_seq.'):
        reference = references.get(row.get('ref_id'))
        if reference is None:
            continue
        try:
            begin, end = int(row['seq_align_beg']), int(row['seq_align_end'])
            db_begin, db_end = int(row['db_align_beg']), int(row['db_align_end'])
        except (KeyError, TypeError, ValueError):
            continue
        accession = row.get('pdbx_db_accession') or reference['pdbx_db_accession']
        entity_id = reference['entity_id']
        if end - begin == db_end - db_begin:
            pairs = [(begin + offset, db_begin + offset) for offset in range(end - begin + 1)]
        else:
            # Internal insertions or deletions (e.g. a receptor with a shortened loop, or a
            # mini-G protein): align the segment to the deposited UniProt sequence.
            pairs = _gapped_pairs(block, entity_id, reference, begin, end, db_begin, db_end)
        positions = result.setdefault(entity_id, {})
        for position, db_position in pairs:
            positions[position] = (accession, db_position)
        alignments[row.get('align_id')] = entity_id
    for row in _category_rows(block, '_struct_ref_seq_dif.'):
        native, observed = row.get('db_mon_id'), row.get('mon_id')
        if not native or native == observed:
            continue  # Tags and linkers have no UniProt residue; they are already unmapped.
        entity = alignments.get(row.get('align_id'))
        try:
            position = int(row['seq_num'])
        except (KeyError, TypeError, ValueError):
            continue
        if entity is not None:
            result.get(entity, {}).pop(position, None)
            continue
        # Without align_id, remove the position only where it maps to the same UniProt entry.
        accession = row.get('pdbx_seq_db_accession_code')
        for positions in result.values():
            if positions.get(position, (None,))[0] == accession:
                positions.pop(position)
    return result


def _one_letter(name):
    """One-letter code of a polymer residue; X for residues without one.

    Modified amino acids get their parent's letter (MSE -> M). Terminal caps such as NH2
    (C-terminal amide of peptide hormones) or ACE have no one-letter code and become X, so
    the sequence keeps the deposited numbering. Caps have no UniProt position, so they never
    enter the receptor metrics.
    """
    residue = gemmi.find_tabulated_residue(name)
    code = residue.one_letter_code.strip() if residue is not None else ''
    return code.upper() if code else 'X'


def _residue_atoms(residue):
    # Select one alternate conformer for the whole residue; retain shared atoms.
    occupancies = {}
    for atom in residue:
        if atom.altloc != "\x00":
            occupancies[atom.altloc] = occupancies.get(atom.altloc, 0.0) + atom.occ
    selected = min(occupancies, key=lambda alt: (-occupancies[alt], alt)) if occupancies else None
    atoms = {}
    for atom in residue:
        if atom.element.name in {"H", "D"} or atom.occ <= 0:
            continue
        if atom.altloc not in ("\x00", selected):
            continue
        if atom.name in atoms:
            raise ValueError(f"Duplicate atom {atom.name} in {residue}")
        atoms[atom.name] = Atom(atom.name, atom.element.name, np.array(list(atom.pos)))
    return atoms


def load_structure(path: Path, model_index: int = 0, *, entity_id: str | None = None) -> StructureData:
    """Read a structure, or only one requested entity for template extraction."""
    path = Path(path)
    if path.suffix.lower() not in {".cif", ".mmcif", ".pdb", ".ent"}:
        raise ValueError(f"Expected a .cif, .mmcif, or .pdb file: {path}")
    structure = gemmi.read_structure(str(path))
    if not 0 <= model_index < len(structure):
        raise ValueError(f"Model {model_index} does not exist in {path}")
    if path.suffix.lower() in {".pdb", ".ent"}:
        structure.setup_entities()
        structure.assign_label_seq_id()
        for entity in structure.entities:
            if entity_id is not None and entity.name != entity_id:
                continue
            if entity.entity_type == gemmi.EntityType.Polymer and not entity.full_sequence:
                raise ValueError(f"{path}: PDB SEQRES is required. Use the deposited mmCIF file.")
        block = structure.make_mmcif_document().sole_block()
    else:
        block = gemmi.cif.read_file(str(path)).sole_block()
    descriptions = {r['id']: r.get('pdbx_description') or r['id'] for r in _category_rows(block, '_entity.')}
    compound_names = {r['id']: r.get('name') for r in _category_rows(block, '_chem_comp.')}
    for row in _category_rows(block, '_pdbx_entity_nonpoly.'):
        if row.get('name'):
            compound_names[row['comp_id']] = row['name']
    accessions = {}
    for row in _category_rows(block, '_struct_ref.'):
        if row.get('db_name') == 'UNP':
            accessions.setdefault(row['entity_id'], []).append(row['pdbx_db_accession'])
    reference_positions = _uniprot_positions(block)
    entities = {sub: entity for entity in structure.entities for sub in entity.subchains}
    if entity_id is not None and not any(entity.name == entity_id for entity in structure.entities):
        raise ValueError(f'Entity {entity_id} does not exist in {path}')
    selected_subchains = {sub for sub, entity in entities.items()
                          if entity_id is None or entity.name == entity_id}
    proteins, ligands = {}, {}
    water_present = False
    for chain in structure[model_index]:
        for residue in chain:
            # Select the search hit before reading atoms or validating sequences.
            if entity_id is not None and residue.subchain not in selected_subchains:
                continue
            if residue.is_water():
                water_present = True
                continue
            sub = residue.subchain
            entity = entities.get(sub)
            if entity is None:
                raise ValueError(f"Missing entity metadata for chain {sub} in {path}")
            atoms = _residue_atoms(residue)
            if entity.entity_type == gemmi.EntityType.Polymer:
                if entity.polymer_type != gemmi.PolymerType.PeptideL:
                    raise ValueError(f"{path}: chain {sub} is not a protein; this pipeline supports proteins and small molecules.")
                if residue.label_seq is None:
                    raise ValueError(f"Missing label_seq_id for {sub}:{residue.seqid} in {path}")
                if sub not in proteins:
                    monomers = list(entity.full_sequence)
                    sequence = ''.join(_one_letter(name) for name in monomers)
                    if not sequence or not set(sequence) <= set('ACDEFGHIKLMNPQRSTVWYX'):
                        raise ValueError(f"Unsupported protein sequence for chain {sub} in {path}")
                    proteins[sub] = Protein(sub, chain.name, entity.name, descriptions.get(entity.name, sub),
                                            sequence, monomers, {}, {}, tuple(accessions.get(entity.name, [])),
                                            reference_positions.get(entity.name, {}))
                protein = proteins[sub]
                position = residue.label_seq
                if position in protein.residues:
                    raise ValueError(f"Microheterogeneous residue at {sub}:{position}; resolve it before prediction.")
                if not 1 <= position <= len(protein.sequence):
                    raise ValueError(f"Invalid sequence position {sub}:{position}")
                protein.residues[position] = atoms
                protein.residue_names[position] = residue.name
            else:
                key = f'{sub}:{residue.name}:{residue.seqid}'
                if key in ligands:
                    raise ValueError(f"Duplicate ligand {key}")
                ligands[key] = Ligand(key, sub, residue.name, atoms, compound_names.get(residue.name))
    entry_id = block.find_value('_entry.id') or structure.name
    revision_history = block.get_mmcif_category('_pdbx_audit_revision_history.')
    return StructureData(path, str(entry_id).strip("'\"").upper(), proteins, ligands,
                         water_present, revision_history)


def inspect_files(paths):
    """Print the exact identifiers used by CaseSpec. No role assignment is hidden."""
    for path in paths:
        data = load_structure(path)
        print(f'\n{data.path.name} ({data.entry_id})')
        for chain in data.proteins.values():
            print(f'  Protein {chain.chain_id} (author {chain.author_chain_id}): {chain.description}; '
                  f'{len(chain.sequence)} residues, {len(chain.residues)} resolved')
        for ligand in data.ligands.values():
            print(f'  Molecule {ligand.key}: {len(ligand.atoms)} heavy atoms')
