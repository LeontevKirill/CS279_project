"""Receptor-batch G-protein interface definition and interface RMSDs."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from gpcr_pipeline.interfaces import define_interface, interface_rmsds, natural_positions
from gpcr_pipeline.models import CaseSpec
from gpcr_pipeline.structures import load_structure

ROTATION = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]


def test_uniprot_mapping_keeps_only_natural_residues(structure_factory):
    data = load_structure(structure_factory('mapped.cif', mutation_at=3))
    assert data.proteins['A'].reference_positions == {1: ('P12345', 11), 2: ('P12345', 12), 4: ('P12345', 14)}
    assert natural_positions(data.proteins['A'], ('P12345',)) == {1: 11, 2: 12, 4: 14}
    assert natural_positions(data.proteins['B'], ('P12345',)) == {}


def _batch(structure_factory, **shifts):
    specs, references = [], []
    for name, shift in shifts.items():
        path = structure_factory(f'{name}.cif', partner_shift=shift)
        specs.append(CaseSpec(path, 'A', gprotein_chains=('B',), receptor_accessions=('P12345',)))
        references.append(load_structure(path))
    return specs, references


def test_interface_uses_cutoff_and_consensus(structure_factory):
    specs, references = _batch(structure_factory, near=None, far=np.array([0.0, 0.0, 60.0]))
    definition = define_interface(specs, references, ('P12345',), 10.0, 0.5)
    # Residue 2 (UniProt 12) is unresolved and never counts as a contact.
    assert definition['residues'] == [11, 13, 14]
    assert definition['contact_fraction'] == {'11': 0.5, '13': 0.5, '14': 0.5}
    assert len(definition['structures']) == 2
    with pytest.raises(ValueError, match='80%'):
        define_interface(specs, references, ('P12345',), 10.0, 0.8)


def test_no_bound_structure_gives_no_interface(structure_factory):
    path = structure_factory('apo.cif', partner=False)
    spec = CaseSpec(path, 'A', receptor_accessions=('P12345',))
    assert define_interface([spec], [load_structure(path)], ('P12345',), 10.0, 0.8) is None


def _case(reference_path):
    reference = load_structure(reference_path)
    spec = CaseSpec(reference_path, 'A', gprotein_chains=('B',), receptor_accessions=('P12345',))
    return SimpleNamespace(spec=spec, reference=reference, protein_map={'A': 'A', 'B': 'B'})


def _definition(residues):
    return {'residues': residues, 'sha256': 'test'}


def test_rigid_motion_gives_zero_interface_rmsd(structure_factory):
    case = _case(structure_factory('reference.cif'))
    moved = load_structure(structure_factory('moved.cif', rotation=ROTATION, translation=[5.0, -2.0, 1.0]))
    metrics, audit = interface_rmsds(case, moved, _definition([11, 13, 14]), ('P12345',))
    assert metrics['rmsd_interface_receptor_aligned'] == pytest.approx(0, abs=1e-6)
    assert metrics['rmsd_interface_interface_aligned'] == pytest.approx(0, abs=1e-6)
    assert audit['interface_atoms_compared'] == 12 and audit['interface_atoms_assumed_aligned'] == 0


def test_missing_interface_residues_count_as_perfectly_aligned(structure_factory):
    case = _case(structure_factory('reference.cif'))
    predicted = load_structure(structure_factory('predicted.cif'))
    for atom in predicted.proteins['A'].residues[4].values():
        atom.xyz = atom.xyz + np.array([0.0, 0.0, 3.0])
    resolved, _ = interface_rmsds(case, predicted, _definition([11, 13, 14]), ('P12345',))
    # UniProt 12 is unresolved and 99 is outside the construct: 8 extra atoms with zero deviation.
    padded, audit = interface_rmsds(case, predicted, _definition([11, 12, 13, 14, 99]), ('P12345',))
    assert resolved['rmsd_interface_interface_aligned'] > 0
    assert audit['interface_atoms_total'] == 20 and audit['interface_atoms_assumed_aligned'] == 8
    for column in resolved:
        assert padded[column] == pytest.approx(resolved[column] * math.sqrt(12 / 20))


def test_receptor_fit_and_interface_fit_differ(structure_factory):
    case = _case(structure_factory('reference.cif'))
    predicted = load_structure(structure_factory('predicted.cif'))
    for atom in predicted.proteins['A'].residues[4].values():
        atom.xyz = atom.xyz + np.array([0.0, 0.0, 3.0])
    # Interface = residues 13 and 14 only; the receptor fit also uses residue 11.
    metrics, _ = interface_rmsds(case, predicted, _definition([13, 14]), ('P12345',))
    assert metrics['rmsd_interface_receptor_aligned'] > metrics['rmsd_interface_interface_aligned']
