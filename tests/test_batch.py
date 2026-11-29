"""prepare -> predict each case -> analyze produces one dataset and tolerates missing cases."""

import json

from gpcr_pipeline.batch import analyze_run, predict_case, prepare_run
from gpcr_pipeline.models import CaseSpec, PipelineSettings, Prediction
from gpcr_pipeline.structures import load_structure


class CopyPredictor:
    """Test-only predictor: the 'prediction' is the experimental structure itself."""

    def __init__(self, name):
        self.name = name
        self.calls = 0

    def predict(self, case, output_dir):
        import gemmi
        self.calls += 1
        selected = output_dir / 'selected'
        selected.mkdir(parents=True)
        structure = gemmi.read_structure(str(case.reference.path))
        for chain in structure[0]:
            for residue in chain:
                if residue.subchain in case.ligand_map.get('C:LIG:401', '') or residue.subchain == 'C':
                    residue.subchain = case.ligand_map.get('C:LIG:401', residue.subchain)
        for entity in structure.entities:
            if entity.entity_type == gemmi.EntityType.NonPolymer and 'C:LIG:401' in case.ligand_map:
                entity.subchains = [case.ligand_map['C:LIG:401']]
        structure.make_mmcif_document().write_file(str(selected / 'model.cif'))
        return Prediction(selected / 'model.cif', 0.9, 1, 0, {})


class FixtureAffinity:
    def estimate(self, path, receptor, partners):
        return {'ba_val': -10.0 if path.stem == 'experimental' else -9.0}


def _cases(structure_factory, tmp_path):
    cases = []
    for name in ('first', 'second'):
        path = structure_factory(f'{name}.cif', partner=True, ligand=True)
        data = load_structure(path)
        cases.append(CaseSpec(path, 'A', tuple(data.ligands), ('B',), receptor_accessions=('P12345',),
                              case_id=name))
    return cases


def test_batch_run_predicts_cases_separately_and_analyzes_together(structure_factory, tmp_path):
    run_dir = tmp_path / 'run'
    cases = _cases(structure_factory, tmp_path)
    config = prepare_run(run_dir, cases, ['AF3', 'Boltz-1'], PipelineSettings(cache_dir=tmp_path / 'cache'))
    assert config['case_ids'] == ['first', 'second']

    predictors = [CopyPredictor('AF3'), CopyPredictor('Boltz-1')]
    predict_case(run_dir, 0, predictors)
    predict_case(run_dir, 0, predictors)  # Finished predictors are skipped.
    assert [p.calls for p in predictors] == [1, 1]

    # Case 1 has no predictions yet: it is reported, the rest is analyzed.
    summary = analyze_run(run_dir, affinity=FixtureAffinity())
    assert summary == {'analyzed': 1, 'incomplete': 1, 'failed': 0, 'cases': 2}
    rows = json.loads((run_dir / 'dataset.json').read_text())
    assert [row['predictor'] for row in rows] == ['Experiment', 'AF3', 'Boltz-1']
    assert (run_dir / 'structures' / 'first_AF3.cif').exists()

    predict_case(run_dir, 1, predictors)
    summary = analyze_run(run_dir, affinity=FixtureAffinity())
    assert summary['analyzed'] == 2 and summary['incomplete'] == 0
    manifest = json.loads((run_dir / 'run_manifest.json').read_text())
    assert manifest['receptor_batches'][0]['interface_residues'] == [11, 13, 14]
