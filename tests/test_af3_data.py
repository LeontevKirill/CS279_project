import json
import sys
from types import SimpleNamespace

import pytest

from gpcr_pipeline.af3_data import fill_msas


def install_fake_af3(monkeypatch, msa):
    class ProteinChain:
        id = 'A'
        unpaired_msa = msa
        paired_msa = ''
        templates = ['template']

    filled = SimpleNamespace(chains=[ProteinChain()], to_json=lambda: '{"ready": true}')
    folding_input = SimpleNamespace(
        ProteinChain=ProteinChain,
        Input=SimpleNamespace(from_json=lambda text, json_path: filled),
    )
    monkeypatch.setitem(sys.modules, 'alphafold3', SimpleNamespace())
    monkeypatch.setitem(sys.modules, 'alphafold3.common', SimpleNamespace(folding_input=folding_input))
    monkeypatch.setitem(sys.modules, 'alphafold3.data', SimpleNamespace(
        msa_server=SimpleNamespace(fill_missing_msas=lambda value: value)))


def test_msa_failure_does_not_become_single_sequence_prediction(monkeypatch, tmp_path):
    install_fake_af3(monkeypatch, '>query\nAAAA\n')
    input_path, output_path = tmp_path / 'input.json', tmp_path / 'ready.json'
    input_path.write_text('{}')
    with pytest.raises(RuntimeError, match='no MSA hits'):
        fill_msas(input_path, output_path)
    assert not output_path.exists()


def test_msa_depth_is_recorded(monkeypatch, tmp_path):
    install_fake_af3(monkeypatch, '>query\nAAAA\n>hit\nAAAV\n')
    input_path, output_path = tmp_path / 'input.json', tmp_path / 'ready.json'
    input_path.write_text('{}')
    fill_msas(input_path, output_path)
    audit = json.loads(output_path.with_suffix('.msa_audit.json').read_text())
    assert audit[0]['unpaired_depth'] == 2
    assert audit[0]['template_count'] == 1
