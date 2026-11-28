"""Check AF3-to-Boltz-2 input translation, MSA reuse, and Boltz-2 sample selection."""

import json

import pytest

from gpcr_pipeline.boltz import boltz_input, reuse_msas, select_boltz_prediction

FOLD_INPUT = {
    'name': 'case', 'modelSeeds': [1], 'dialect': 'alphafold3', 'version': 3,
    'sequences': [
        {'protein': {'id': 'A', 'sequence': 'MKTAYIAK', 'unpairedMsa': None, 'pairedMsa': None,
                     'modifications': [{'ptmType': 'MSE', 'ptmPosition': 1}],
                     'templates': [{'mmcif': 'data_one\n', 'queryIndices': [0], 'templateIndices': [0]},
                                   {'mmcif': 'data_two\n', 'queryIndices': [1], 'templateIndices': [1]}]}},
        {'protein': {'id': 'B', 'sequence': 'GSHMLE', 'unpairedMsa': None, 'pairedMsa': None,
                     'templates': [{'mmcif': 'data_three\n', 'queryIndices': [0], 'templateIndices': [0]}]}},
        {'ligand': {'id': 'C', 'ccdCodes': ['SWO']}},
    ],
}


def test_boltz_input_keeps_chains_ligands_and_templates(tmp_path):
    result = boltz_input(FOLD_INPUT, tmp_path / 'templates')
    assert result['version'] == 1
    assert result['sequences'] == [
        {'protein': {'id': 'A', 'sequence': 'MKTAYIAK', 'modifications': [{'position': 1, 'ccd': 'MSE'}]}},
        {'protein': {'id': 'B', 'sequence': 'GSHMLE'}},
        {'ligand': {'id': 'C', 'ccd': 'SWO'}},
    ]
    assert [(t['chain_id'], t['cif'].rsplit('/', 1)[-1].rsplit('\\', 1)[-1]) for t in result['templates']] == [
        ('A', 'A_1.cif'), ('A', 'A_2.cif'), ('B', 'B_1.cif')]
    assert (tmp_path / 'templates' / 'A_2.cif').read_text() == 'data_two\n'


def test_boltz_gets_only_the_top_templates_per_chain(tmp_path):
    result = boltz_input(FOLD_INPUT, tmp_path / 'templates', templates_per_chain=1)
    assert [(t['chain_id'], t['cif'].replace('\\', '/').rsplit('/', 1)[-1]) for t in result['templates']] == [
        ('A', 'A_1.cif'), ('B', 'B_1.cif')]
    assert (tmp_path / 'templates' / 'A_1.cif').read_text() == 'data_one\n'
    assert not (tmp_path / 'templates' / 'A_2.cif').exists()
    with pytest.raises(ValueError):
        boltz_input(FOLD_INPUT, tmp_path / 'other', templates_per_chain=0)


def test_boltz_input_rejects_multi_component_ligand(tmp_path):
    fold_input = {'sequences': [{'ligand': {'id': 'A', 'ccdCodes': ['NAG', 'NAG']}}]}
    with pytest.raises(ValueError, match='single-component'):
        boltz_input(fold_input, tmp_path)


def test_later_seeds_reuse_first_seed_msas_by_query_sequence(tmp_path):
    msa_dir = tmp_path / 'boltz_results_case' / 'msa'
    msa_dir.mkdir(parents=True)
    (msa_dir / 'case_0.csv').write_text('key,sequence\n-1,GSHMLE\n-1,GSHM-E\n')
    (msa_dir / 'case_1.csv').write_text('key,sequence\n-1,MKTAYIAK\n1,MKTAYIAR\n')
    paths = reuse_msas(tmp_path, FOLD_INPUT)
    assert paths == {'A': msa_dir / 'case_1.csv', 'B': msa_dir / 'case_0.csv'}
    with_msas = boltz_input(FOLD_INPUT, tmp_path / 'templates', paths)
    assert with_msas['sequences'][0]['protein']['msa'] == str(msa_dir / 'case_1.csv')


def test_missing_first_seed_msa_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        reuse_msas(tmp_path, FOLD_INPUT)


def _write_sample(seed_dir, job, sample, score):
    predictions = seed_dir / f'boltz_results_{job}' / 'predictions' / job
    predictions.mkdir(parents=True, exist_ok=True)
    (predictions / f'confidence_{job}_model_{sample}.json').write_text(json.dumps({'confidence_score': score}))
    (predictions / f'{job}_model_{sample}.cif').write_text('fixture')


def test_boltz_selection_uses_confidence_and_deterministic_ties(tmp_path):
    seeds = {1: tmp_path / 'seed-1', 2: tmp_path / 'seed-2'}
    _write_sample(seeds[1], 'job', 0, 0.7)
    _write_sample(seeds[1], 'job', 1, 0.9)
    _write_sample(seeds[2], 'job', 0, 0.9)
    result = select_boltz_prediction(seeds, 'job')
    assert (result.seed, result.sample, result.ranking_score) == (1, 1, 0.9)


def test_boltz_options_match_af3_sampling_and_msa_depth(tmp_path):
    from gpcr_pipeline.boltz import Boltz2, Boltz
    from gpcr_pipeline.models import PipelineSettings

    settings = PipelineSettings(cache_dir=tmp_path, num_recycles=10, num_diffusion_samples=2)
    predictor = Boltz(tmp_path, settings)
    assert predictor.name == 'Boltz-1' and Boltz2 is Boltz
    options = predictor.options(8.9)
    pairs = dict(zip(options, options[1:]))
    assert pairs['--model'] == 'boltz1'
    boltz2 = Boltz(tmp_path, PipelineSettings(cache_dir=tmp_path, boltz_model='boltz2'))
    assert boltz2.name == 'Boltz-2' and dict(zip(o := boltz2.options(8.9), o[1:]))['--model'] == 'boltz2'
    assert pairs['--recycling_steps'] == '10' and pairs['--diffusion_samples'] == '2'
    assert pairs['--sampling_steps'] == '200'
    assert '--subsample_msa' in options and pairs['--num_subsampled_msa'] == '1024'
    assert '--no_kernels' in options  # L4 (8.9): chunked computation instead of generic kernels.
    for capability, chunked in [(7.5, True), (8.0, False), (8.6, True), (9.0, False)]:
        assert ('--no_kernels' in Boltz2(tmp_path, settings).options(capability)) == chunked


def test_boltz_selection_without_outputs_is_an_error(tmp_path):
    with pytest.raises(ValueError, match='no ranked predictions'):
        select_boltz_prediction({1: tmp_path}, 'job')
