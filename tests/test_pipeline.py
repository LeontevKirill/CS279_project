import json
from pathlib import Path
import shutil

import pytest

from gpcr_pipeline.af3 import select_prediction
from gpcr_pipeline.inputs import prepare_case
from gpcr_pipeline.models import CaseSpec, PipelineSettings, Prediction
from gpcr_pipeline.pipeline import run_pipeline, COLUMNS
from gpcr_pipeline.structures import load_structure
from gpcr_pipeline.templates import PdbTemplateSearch


class FixtureTemplates:
    def exclude_receptor_entries(self, accessions):
        assert accessions == {'P12345'}
        return {'9XYZ', '7XYZ'}

    def find(self, protein):
        return [{'mmcif': 'data_test_only\n',
                 'queryIndices': list(range(len(protein.sequence))),
                 'templateIndices': list(range(len(protein.sequence)))}], [{'pdb_id': '8ABC'}]


class FixturePredictor:
    name = 'AF3'

    def predict(self, case, output_dir):
        output_dir.mkdir()
        destination = output_dir / 'model.cif'
        # The fake predictor is confined to tests; it checks orchestration only.
        # Match AF3 chain assignment when the G protein is absent.
        import gemmi
        structure = gemmi.read_structure(str(case.reference.path))
        for chain in structure[0]:
            for residue in chain:
                if residue.subchain == 'C':
                    residue.subchain = case.ligand_map['C:LIG:401']
        for entity in structure.entities:
            if entity.entity_type == gemmi.EntityType.NonPolymer:
                entity.subchains = [case.ligand_map['C:LIG:401']]
        structure.make_mmcif_document().write_file(str(destination))
        return Prediction(destination, 0.8, 1, 0, {})


class FixtureAffinity:
    def __init__(self):
        self.calls = []

    def estimate(self, path, receptor, partners):
        self.calls.append((path, receptor, partners))
        return {'ba_val': -10.0 if path.stem == 'experimental' else -9.0}


@pytest.mark.parametrize('partner,ligand', [(True,True),(True,False),(False,True),(False,False)])
def test_four_compositions_and_dataset_nulls(structure_factory, tmp_path, partner, ligand):
    path = structure_factory('reference.cif', partner=partner, ligand=ligand)
    data = load_structure(path)
    case = CaseSpec(path, 'A', tuple(data.ligands), ('B',) if partner else (),
                    receptor_name='Test receptor', receptor_accessions=('P12345',))
    affinity = FixtureAffinity()
    rows = run_pipeline([case], FixturePredictor(), PipelineSettings(output_dir=tmp_path / 'results', max_templates=4),
                        affinity=affinity, template_search=FixtureTemplates())
    experimental, predicted = rows
    assert experimental['predictor'] == 'Experiment'
    assert predicted['predictor'] == 'AF3'
    assert all(experimental[column] == 0 for column in COLUMNS if column.startswith('rmsd_'))
    assert experimental['binding_energy_predicted'] is None
    assert predicted['binding_energy_experimental'] == (-10 if partner else None)
    assert predicted['binding_energy_predicted'] == (-9 if partner else None)
    for column in ('rmsd_interface_receptor_aligned', 'rmsd_interface_interface_aligned'):
        if partner:
            assert predicted[column] == pytest.approx(0, abs=1e-6)
        else:
            assert predicted[column] is None  # No G-protein-bound structure in the receptor batch.
    assert (predicted['ligand'] is None) == (not ligand)
    assert (predicted['g_protein'] is None) == (not partner)
    assert len(affinity.calls) == (2 if partner else 0)
    if partner:
        assert affinity.calls[0][1:] == ('A', ('B',))
        assert affinity.calls[0][0].exists()
    saved = json.loads((tmp_path / 'results/dataset.json').read_text())
    assert saved == rows
    manifest = json.loads((tmp_path / 'results/run_manifest.json').read_text())
    assert manifest['excluded_template_ids'] == ['7XYZ', '9XYZ']
    assert manifest['excluded_receptor_accessions'] == ['P12345']
    assert manifest['receptor_batches'][0]['interface_residues'] == ([11, 13, 14] if partner else None)


class SecondFixturePredictor(FixturePredictor):
    name = 'Boltz-2'


def test_each_predictor_gets_a_row_and_experiment_is_scored_once(structure_factory, tmp_path):
    path = structure_factory('reference.cif', partner=True, ligand=True)
    data = load_structure(path)
    case = CaseSpec(path, 'A', tuple(data.ligands), ('B',),
                    receptor_name='Test receptor', receptor_accessions=('P12345',))
    affinity = FixtureAffinity()
    rows = run_pipeline([case], [FixturePredictor(), SecondFixturePredictor()],
                        PipelineSettings(output_dir=tmp_path / 'results'),
                        affinity=affinity, template_search=FixtureTemplates())
    assert [row['predictor'] for row in rows] == ['Experiment', 'AF3', 'Boltz-2']
    assert all(row['binding_energy_experimental'] == -10 for row in rows)
    assert [Path(call[0]).stem for call in affinity.calls] == ['experimental', 'predicted', 'predicted']
    case_dir = next((tmp_path / 'results').glob('*/AF3')).parent
    for name in ('AF3', 'Boltz-2'):
        assert (case_dir / name / 'rmsd_audit.json').exists()
        assert (case_dir / name / 'prodigy' / 'scores.json').exists()
    manifest = json.loads((tmp_path / 'results/run_manifest.json').read_text())
    assert manifest['predictors'] == ['AF3', 'Boltz-2']


class NoTemplateSearch:
    def exclude_receptor_entries(self, accessions):
        raise AssertionError('No receptor lookup is needed without templates.')

    def find(self, protein):
        raise AssertionError('No template search is run without templates.')


class RecordingPredictor(FixturePredictor):
    def predict(self, case, output_dir):
        self.fold_input = case.fold_input
        return super().predict(case, output_dir)


def test_default_runs_without_templates(structure_factory, tmp_path):
    path = structure_factory('reference.cif', partner=True, ligand=True)
    data = load_structure(path)
    case = CaseSpec(path, 'A', tuple(data.ligands), ('B',), receptor_accessions=('P12345',))
    predictor = RecordingPredictor()
    assert PipelineSettings().max_templates == 0
    run_pipeline([case], predictor, PipelineSettings(output_dir=tmp_path / 'results'),
                 affinity=FixtureAffinity(), template_search=NoTemplateSearch())
    proteins = [item['protein'] for item in predictor.fold_input['sequences'] if 'protein' in item]
    assert proteins and all(protein['templates'] == [] for protein in proteins)
    manifest = json.loads((tmp_path / 'results/run_manifest.json').read_text())
    assert manifest['templates'].startswith('disabled') and manifest['excluded_template_ids'] == []


def test_duplicate_predictor_names_rejected(structure_factory, tmp_path):
    path = structure_factory('reference.cif')
    with pytest.raises(ValueError, match='distinct names'):
        run_pipeline([CaseSpec(path, 'A')], [FixturePredictor(), FixturePredictor()],
                     PipelineSettings(output_dir=tmp_path / 'results'), template_search=FixtureTemplates())


def test_ranking_selection_uses_model_score_and_deterministic_ties(tmp_path):
    (tmp_path / 'job_ranking_scores.csv').write_text('seed,sample,ranking_score\n2,0,0.9\n1,1,0.9\n1,0,0.1\n')
    selected = tmp_path / 'seed-1_sample-1'
    selected.mkdir()
    (selected / 'job_seed-1_sample-1_model.cif').write_text('fixture')
    (selected / 'job_seed-1_sample-1_summary_confidences.json').write_text('{}')
    result = select_prediction(tmp_path, 'job')
    assert (result.seed, result.sample) == (1, 1)


def test_excluded_entry_never_becomes_a_template(structure_factory, tmp_path):
    path = structure_factory('reference.cif')
    search = PdbTemplateSearch(tmp_path / 'cache', {'9XYZ'})
    search._search = lambda _: [{'identifier': '9XYZ_1'}]
    with pytest.raises(ValueError, match='No usable templates'):
        search.find(load_structure(path).proteins['A'])


def test_template_indices_account_for_unresolved_residues(structure_factory, tmp_path):
    pytest.importorskip('alphafold3')
    path = structure_factory('reference.cif')
    search = PdbTemplateSearch(tmp_path / 'cache', {'8ABC'}, maximum=1)
    shutil.copy2(path, search.cache / '9XYZ.cif')
    search._search = lambda _: [{'identifier': '9XYZ_1'}]
    templates, audit = search.find(load_structure(path).proteins['A'])
    assert templates[0]['queryIndices'] == [0,1,2,3]
    assert templates[0]['templateIndices'] == [0,1,2,3]
    assert audit[0]['resolved_query_coverage'] == 0.75
    import gemmi
    original_history = gemmi.cif.read_file(str(path)).sole_block().get_mmcif_category('_pdbx_audit_revision_history.')
    template_history = gemmi.cif.read_string(templates[0]['mmcif']).sole_block().get_mmcif_category('_pdbx_audit_revision_history.')
    assert min(template_history['revision_date']) == min(original_history['revision_date'])
    assert audit[0]['release_date'] == '2023-01-18'


def test_template_search_ignores_unrelated_amidated_peptide(structure_factory, tmp_path):
    pytest.importorskip('alphafold3')
    import gemmi

    path = structure_factory('reference.cif')
    reference = load_structure(path)
    query = reference.proteins['A']
    structure = gemmi.read_structure(str(path))
    for entity in structure.entities:
        if entity.name == '2':
            entity.full_sequence = [*entity.full_sequence, 'NH2']
    document = structure.make_mmcif_document()
    document.sole_block().set_mmcif_category('_pdbx_audit_revision_history.', reference.revision_history)
    document.write_file(str(path))
    search = PdbTemplateSearch(tmp_path / 'cache', {'8ABC'}, maximum=1)
    shutil.copy2(path, search.cache / '9XYZ.cif')
    search._search = lambda _: [{'identifier': '9XYZ_1'}]

    templates, audit = search.find(query)

    assert len(templates) == 1
    assert audit[0]['entity_id'] == '1'
    assert audit[0]['chain_id'] == 'A'
    assert templates[0]['queryIndices'] == [0, 1, 2, 3]
    assert templates[0]['templateIndices'] == [0, 1, 2, 3]
    extracted = load_structure(path, entity_id='1')
    assert set(extracted.proteins) == {'A'}
    assert not extracted.ligands
    # A genuinely unsupported selected entity must still fail validation.
    with pytest.raises(ValueError, match='Unsupported protein sequence'):
        load_structure(path, entity_id='2')
    with pytest.raises(ValueError, match='Unsupported protein sequence'):
        load_structure(path)


def test_template_entity_must_exist(structure_factory):
    path = structure_factory('reference.cif')
    with pytest.raises(ValueError, match='Entity 99 does not exist'):
        load_structure(path, entity_id='99')


def test_missing_template_release_date_is_reported_before_inference(structure_factory, tmp_path):
    pytest.importorskip('alphafold3')
    import gemmi

    path = structure_factory('reference.cif')
    reference = load_structure(path)
    # Gemmi's structure writer does not retain the source revision-history table.
    gemmi.read_structure(str(path)).make_mmcif_document().write_file(str(path))
    search = PdbTemplateSearch(tmp_path / 'cache', {'8ABC'}, maximum=1)
    shutil.copy2(path, search.cache / '9XYZ.cif')
    search._search = lambda _: [{'identifier': '9XYZ_1'}]
    with pytest.raises(ValueError, match='release-date metadata'):
        search.find(reference.proteins['A'])


def test_receptor_exclusion_blocks_entire_complex_for_other_chain_queries(structure_factory, tmp_path):
    class Session:
        def post(self, url, *, json, timeout):
            assert json['return_type'] == 'entry'
            assert json['request_options']['return_all_hits'] is True
            assert json['query']['nodes'][1]['parameters']['value'] == ['Q9NQS5']
            return type('Response', (), {
                'status_code': 200,
                'raise_for_status': lambda self: None,
                'json': lambda self: {'result_set': [{'identifier': '8J18'}, {'identifier': '8J19'}]},
            })()

    search = PdbTemplateSearch(tmp_path / 'cache', {'8J19'}, session=Session())
    assert search.exclude_receptor_entries({'Q9NQS5'}) == {'8J18', '8J19'}
    search._search = lambda _: [{'identifier': '8J18_2'}, {'identifier': '8J19_2'}]
    # Query another protein: the entire GPR84 complex must still be excluded.
    query = load_structure(structure_factory('reference.cif')).proteins['B']
    with pytest.raises(ValueError, match='No usable templates'):
        search.find(query)


def test_overlapping_roles_rejected(structure_factory):
    path = structure_factory('reference.cif')
    with pytest.raises(ValueError, match='overlap'):
        prepare_case(CaseSpec(path, 'A', gprotein_chains=('A',)), PipelineSettings(), FixtureTemplates())


def test_notebook_cells_compile():
    notebook = json.loads((Path(__file__).parents[1] / 'CS279_Project.ipynb').read_text())
    for index, cell in enumerate(notebook['cells']):
        if cell['cell_type'] == 'code':
            compile(''.join(cell['source']), f'notebook cell {index}', 'exec')
