"""RMSD metrics with one receptor fit for ligand and G-protein placement."""

import numpy as np

from .models import PreparedCase, StructureData


def rigid_fit(mobile, reference):
    mobile, reference = np.asarray(mobile), np.asarray(reference)
    if mobile.shape != reference.shape or mobile.ndim != 2 or mobile.shape[1] != 3 or len(mobile) < 3:
        raise ValueError('A rigid fit requires at least three corresponding 3D atoms.')
    centered_mobile = mobile - mobile.mean(axis=0)
    centered_reference = reference - reference.mean(axis=0)
    if min(np.linalg.matrix_rank(centered_mobile), np.linalg.matrix_rank(centered_reference)) < 2:
        raise ValueError('Cannot fit collinear atoms.')
    left, _, right = np.linalg.svd(centered_mobile.T @ centered_reference)
    correction = np.eye(3)
    correction[-1, -1] = np.linalg.det(left @ right)
    rotation = left @ correction @ right
    translation = reference.mean(axis=0) - mobile.mean(axis=0) @ rotation
    return rotation, translation


def rmsd(mobile, reference):
    mobile, reference = np.asarray(mobile), np.asarray(reference)
    if mobile.shape != reference.shape or mobile.size == 0:
        raise ValueError('RMSD requires non-empty matched coordinates.')
    result = float(np.sqrt(np.mean(np.sum((mobile - reference) ** 2, axis=1))))
    if not np.isfinite(result):
        raise ValueError('Non-finite RMSD.')
    return result


def natural_positions(protein, accessions) -> dict[int, int]:
    """Full-sequence position -> UniProt position for natural receptor residues only.

    Tags, linkers, fusion proteins, and positions listed as differing from UniProt are absent.
    """
    accessions = set(accessions)
    return {position: number for position, (accession, number) in protein.reference_positions.items()
            if accession in accessions}


def protein_atom_pairs(reference, predicted, atom_names=None):
    if reference.sequence != predicted.sequence:
        raise ValueError(f'Predicted sequence for {predicted.chain_id} differs from input chain {reference.chain_id}.')
    pairs = []
    for position, reference_atoms in sorted(reference.residues.items()):
        predicted_atoms = predicted.residues.get(position, {})
        names = sorted(reference_atoms) if atom_names is None else atom_names
        for name in names:
            if name not in reference_atoms:
                continue  # Unresolved experimental atoms have no reference coordinate.
            if name == 'OXT':
                continue  # C-terminal extra oxygen: present or absent by file-writing convention.
            if name not in predicted_atoms:
                raise ValueError(f'Prediction is missing reference atom {predicted.chain_id}:{position}:{name}')
            if reference_atoms[name].element != predicted_atoms[name].element:
                raise ValueError(f'Atom element mismatch at {reference.chain_id}:{position}:{name}')
            pairs.append((position, name, reference_atoms[name], predicted_atoms[name]))
    return pairs


def measure(case: PreparedCase, predicted: StructureData, backbone_atoms=('N', 'CA', 'C', 'O'), *,
            receptor_accessions):
    """Receptor atoms are natural receptor residues only (UniProt-mapped, not mutated)."""
    reference = case.reference
    natural = natural_positions(reference.proteins[case.spec.receptor_chain], receptor_accessions)
    if not natural:
        raise ValueError(f'{case.spec.structure}: no UniProt mapping for the receptor chain.')
    groups = {'receptor': [], 'proteins': [], 'ligands': []}
    for chain in (case.spec.receptor_chain, *case.spec.gprotein_chains):
        mapped = case.protein_map[chain]
        if mapped not in predicted.proteins:
            raise ValueError(f'Predicted protein chain {mapped} is missing.')
        pairs = protein_atom_pairs(reference.proteins[chain], predicted.proteins[mapped], backbone_atoms)
        if chain == case.spec.receptor_chain:
            pairs = [pair for pair in pairs if pair[0] in natural]
        group = 'receptor' if chain == case.spec.receptor_chain else 'proteins'
        groups[group].extend((ref.xyz, pred.xyz) for _, _, ref, pred in pairs)
    ligand_counts = {}
    for key in case.spec.ligand_ids:
        ligand = reference.ligands[key]
        hits = [m for m in predicted.ligands.values() if m.chain_id == case.ligand_map[key] and m.ccd == ligand.ccd]
        if len(hits) != 1:
            raise ValueError(f'Cannot uniquely match predicted ligand {key}.')
        for name, atom in sorted(ligand.atoms.items()):
            partner = hits[0].atoms.get(name)
            if partner is None or partner.element != atom.element:
                raise ValueError(f'Missing or mismatched CCD atom {key}:{name}')
            groups['ligands'].append((atom.xyz, partner.xyz))
        ligand_counts[key] = len(ligand.atoms)
    arrays = {name: (np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs]))
              for name, pairs in groups.items()}
    receptor_ref, receptor_pred = arrays['receptor']
    rotation, translation = rigid_fit(receptor_pred, receptor_ref)
    metrics = {'rmsd_receptor': rmsd(receptor_pred @ rotation + translation, receptor_ref)}
    for group, column in [('ligands', 'rmsd_ligands_receptor_aligned'),
                          ('proteins', 'rmsd_proteins_receptor_aligned')]:
        ref, pred = arrays[group]
        metrics[column] = rmsd(pred @ rotation + translation, ref) if len(ref) else None
    # Total RMSD has its own global fit over the selected complex.
    total_ref = np.concatenate([ref for ref, _ in arrays.values() if len(ref)])
    total_pred = np.concatenate([pred for _, pred in arrays.values() if len(pred)])
    total_rotation, total_translation = rigid_fit(total_pred, total_ref)
    metrics['rmsd_total'] = rmsd(total_pred @ total_rotation + total_translation, total_ref)
    audit = {'protein_atom_names': list(backbone_atoms),
             'receptor_residues': 'natural receptor residues only (UniProt-mapped; no tags, fusions, or mutations)',
             'atom_counts': {name: len(pairs) for name, pairs in groups.items()},
             'ligand_atom_counts': ligand_counts,
             'ligand_mapping': 'CCD atom name; no ligand refit or symmetry permutation',
             'receptor_fit_rotation': rotation.tolist(), 'receptor_fit_translation': translation.tolist()}
    return metrics, audit
