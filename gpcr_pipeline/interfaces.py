"""Receptor-batch G-protein interfaces in UniProt numbering, and interface RMSDs.

All cases of one receptor (same UniProt accession) form a receptor batch. The
G-protein interface is defined once per batch from the experimental structures,
before any prediction, and then scored in every case of that receptor, including
cases without a G protein.
"""

from collections import Counter
import hashlib
import json

import numpy as np

from .metrics import rigid_fit


def natural_positions(protein, accessions) -> dict[int, int]:
    """Full-sequence position -> UniProt position for natural receptor residues only."""
    accessions = set(accessions)
    return {position: number for position, (accession, number) in protein.reference_positions.items()
            if accession in accessions}


def contact_residues(data, spec, accessions, cutoff: float) -> set[int]:
    """UniProt positions of natural receptor residues with a heavy atom within `cutoff` Å of a G protein."""
    receptor = data.proteins[spec.receptor_chain]
    natural = natural_positions(receptor, accessions)
    partner = np.array([atom.xyz for chain in spec.gprotein_chains
                        for atoms in data.proteins[chain].residues.values() for atom in atoms.values()])
    if not len(partner):
        raise ValueError(f'{spec.structure}: the selected G-protein chains have no resolved atoms.')
    limit = cutoff ** 2
    contacts = set()
    for position, atoms in receptor.residues.items():
        if position not in natural or not atoms:
            continue
        xyz = np.array([atom.xyz for atom in atoms.values()])
        if (((xyz[:, None, :] - partner[None, :, :]) ** 2).sum(axis=-1) <= limit).any():
            contacts.add(natural[position])
    return contacts


def define_interface(cases, references, accessions, cutoff: float, consensus: float) -> dict | None:
    """Consensus receptor residues contacting the G protein in >= `consensus` of bound structures.

    Each distinct experimental selection (file, receptor chain, G-protein chains) counts once.
    The denominator is the number of G-protein-bound structures in the batch; a residue that is
    unresolved in a structure does not count as a contact there. Returns None without any
    G-protein-bound structure.
    """
    if cutoff <= 0 or not 0 < consensus <= 1:
        raise ValueError('Interface cutoff must be positive and consensus in (0, 1].')
    contributors, seen = [], set()
    for spec, data in zip(cases, references, strict=True):
        key = (str(data.path.resolve()), spec.receptor_chain, tuple(sorted(spec.gprotein_chains)))
        if not spec.gprotein_chains or key in seen:
            continue
        seen.add(key)
        if not natural_positions(data.proteins[spec.receptor_chain], accessions):
            raise ValueError(f'{spec.structure}: no UniProt mapping for the receptor chain. Use the deposited mmCIF.')
        contributors.append((spec, data, contact_residues(data, spec, accessions, cutoff)))
    if not contributors:
        return None
    counts = Counter(position for *_, contacts in contributors for position in contacts)
    fractions = {position: count / len(contributors) for position, count in sorted(counts.items())}
    residues = [position for position, fraction in fractions.items() if fraction >= consensus - 1e-9]
    if not residues:
        raise ValueError(f'No receptor residue contacts the G protein in {consensus:.0%} of bound structures.')
    definition = {
        'receptor_accessions': sorted(accessions),
        'cutoff_angstrom': cutoff,
        'consensus_fraction': consensus,
        'numbering': 'UniProt; natural receptor residues only',
        'residues': residues,
        'contact_fraction': {str(position): fraction for position, fraction in fractions.items()},
        'structures': [{'structure': str(spec.structure), 'entry_id': data.entry_id,
                        'receptor_chain': spec.receptor_chain, 'gprotein_chains': list(spec.gprotein_chains),
                        'contact_residues': len(contacts)} for spec, data, contacts in contributors],
    }
    definition['sha256'] = hashlib.sha256(json.dumps(
        {k: definition[k] for k in ('receptor_accessions', 'cutoff_angstrom', 'consensus_fraction', 'residues')},
        sort_keys=True).encode()).hexdigest()
    return definition


def interface_rmsds(case, predicted, definition, accessions, backbone_atoms=('N', 'CA', 'C', 'O')):
    """Receptor-aligned and interface-aligned backbone RMSD over the batch interface residues.

    Interface atoms without a coordinate in either structure (not in the construct, mutated,
    unresolved) count as perfectly aligned: they add zero deviation but stay in the denominator.
    """
    reference = case.reference.proteins[case.spec.receptor_chain]
    model = predicted.proteins[case.protein_map[case.spec.receptor_chain]]
    if reference.sequence != model.sequence:
        raise ValueError(f'Predicted receptor sequence differs from input chain {reference.chain_id}.')
    natural = natural_positions(reference, accessions)
    if not natural:
        raise ValueError(f'{case.spec.structure}: no UniProt mapping for the receptor chain.')

    def pairs(positions):
        result = []
        for position in positions:
            ref_atoms, model_atoms = reference.residues.get(position, {}), model.residues.get(position, {})
            result.extend((ref_atoms[name].xyz, model_atoms[name].xyz) for name in backbone_atoms
                          if name in ref_atoms and name in model_atoms)
        return result

    # Receptor frame: natural receptor residues only; fusion proteins and tags are not fitted.
    receptor_pairs = pairs(sorted(natural))
    ref_fit, model_fit = (np.array(side) for side in zip(*receptor_pairs))
    rotation, translation = rigid_fit(model_fit, ref_fit)

    by_uniprot = {number: position for position, number in natural.items()}
    interface = [by_uniprot[number] for number in definition['residues'] if number in by_uniprot]
    interface_pairs = pairs(interface)
    total_atoms = len(definition['residues']) * len(backbone_atoms)
    audit = {'interface_sha256': definition['sha256'], 'interface_residues': len(definition['residues']),
             'interface_atoms_total': total_atoms, 'interface_atoms_compared': len(interface_pairs),
             'interface_atoms_assumed_aligned': total_atoms - len(interface_pairs),
             'receptor_fit_atoms_natural': len(receptor_pairs)}
    if len(interface_pairs) < 3:
        audit['note'] = 'Fewer than three interface atoms resolved; interface RMSDs not computed.'
        return {'rmsd_interface_receptor_aligned': None, 'rmsd_interface_interface_aligned': None}, audit
    ref_xyz, model_xyz = (np.array(side) for side in zip(*interface_pairs))

    def padded_rmsd(moved):
        value = float(np.sqrt(((moved - ref_xyz) ** 2).sum() / total_atoms))
        if not np.isfinite(value):
            raise ValueError('Non-finite interface RMSD.')
        return value

    local_rotation, local_translation = rigid_fit(model_xyz, ref_xyz)
    metrics = {
        'rmsd_interface_receptor_aligned': padded_rmsd(model_xyz @ rotation + translation),
        'rmsd_interface_interface_aligned': padded_rmsd(model_xyz @ local_rotation + local_translation),
    }
    return metrics, audit
