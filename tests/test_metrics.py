import numpy as np
import pytest

from gpcr_pipeline.metrics import measure, rigid_fit
from gpcr_pipeline.models import CaseSpec, PreparedCase
from gpcr_pipeline.structures import load_structure

ACCESSIONS = ('P12345',)


def make_case(path):
    data = load_structure(path)
    spec = CaseSpec(path, 'A', tuple(data.ligands), ('B',) if 'B' in data.proteins else ())
    return PreparedCase(spec, data, 'test', {}, {key: key for key in data.proteins},
                        {key: ligand.chain_id for key, ligand in data.ligands.items()})


def test_global_motion_does_not_change_rmsd(structure_factory):
    reference = structure_factory('reference.cif')
    predicted = structure_factory('prediction.cif', rotation=[[0,-1,0],[1,0,0],[0,0,1]], translation=[10,20,-5])
    metrics, audit = measure(make_case(reference), load_structure(predicted), receptor_accessions=ACCESSIONS)
    assert all(abs(value) < 1e-6 for value in metrics.values())
    assert audit['atom_counts'] == {'receptor': 12, 'proteins': 12, 'ligands': 3}


def test_ligand_and_partner_displacements_are_not_refitted(structure_factory):
    reference = structure_factory('reference.cif')
    predicted = structure_factory('prediction.cif', ligand_shift=[0,0,5], partner_shift=[0,7,0])
    metrics, _ = measure(make_case(reference), load_structure(predicted), receptor_accessions=ACCESSIONS)
    assert metrics['rmsd_receptor'] == pytest.approx(0, abs=1e-6)
    assert metrics['rmsd_ligands_receptor_aligned'] == pytest.approx(5)
    assert metrics['rmsd_proteins_receptor_aligned'] == pytest.approx(7)
    assert metrics['rmsd_total'] > 0


def test_missing_molecules_return_null(structure_factory):
    path = structure_factory('apo.cif', ligand=False, partner=False)
    metrics, _ = measure(make_case(path), load_structure(path), receptor_accessions=ACCESSIONS)
    assert metrics['rmsd_ligands_receptor_aligned'] is None
    assert metrics['rmsd_proteins_receptor_aligned'] is None


def test_missing_predicted_atom_is_an_error(structure_factory):
    path = structure_factory('reference.cif')
    predicted = load_structure(path)
    del predicted.ligands['C:LIG:401'].atoms['O1']
    with pytest.raises(ValueError, match='CCD atom'):
        measure(make_case(path), predicted, receptor_accessions=ACCESSIONS)


def test_receptor_metrics_ignore_non_natural_residues(structure_factory):
    # Position 4 is listed as an engineered mutation, so it is not a natural receptor residue.
    reference = structure_factory('reference.cif', mutation_at=4)
    predicted = load_structure(structure_factory('prediction.cif'))
    for atom in predicted.proteins['A'].residues[4].values():
        atom.xyz = atom.xyz + np.array([0.0, 0.0, 4.0])
    metrics, audit = measure(make_case(reference), predicted, receptor_accessions=ACCESSIONS)
    assert metrics['rmsd_receptor'] == pytest.approx(0, abs=1e-6)
    assert audit['atom_counts']['receptor'] == 8


def test_template_roundtrip_retains_unresolved_sequence_positions(structure_factory, tmp_path):
    pytest.importorskip('alphafold3')
    from gpcr_pipeline.af3_templates import Af3TemplateReader
    reference = Af3TemplateReader().read(structure_factory('reference.cif'), '1')
    path = tmp_path / 'template.cif'
    path.write_text(reference.structure.to_mmcif())
    template = load_structure(path).proteins['A']
    assert template.sequence == 'ASGK'
    assert set(template.residues) == {1, 3, 4}


def test_reflection_is_not_treated_as_rotation():
    ref = np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1]], dtype=float)
    mobile = ref * [-1,1,1]
    rotation, translation = rigid_fit(mobile, ref)
    assert np.linalg.det(rotation) == pytest.approx(1)
    assert not np.allclose(mobile @ rotation + translation, ref)
