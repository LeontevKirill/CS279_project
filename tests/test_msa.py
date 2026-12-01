"""MSA collection: parsing, caching, Boltz CSV conversion, and use in AF3 inputs."""

import io
import json
import tarfile

import pytest

from gpcr_pipeline.boltz import boltz_input
from gpcr_pipeline.msa import attach_msas, boltz_csv, case_msas, parse_result


def archive(files):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode='w') as tar:
        for name, text in files.items():
            data = text.encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def test_result_parsing_merges_uniref_and_environmental_hits():
    content = archive({
        'uniref.a3m': '>101\nAAAA\n>hit1\nAAAV\n\x00>102\nCCCC\n>hit2\nCCCA\n',
        'bfd.mgnify30.metaeuk30.smag30.a3m': '>101\nAAAA\n>env1\nAVAA\n\x00',
    })
    first, second, again = parse_result(content, False, [101, 102, 101])
    assert first == '>101\nAAAA\n>hit1\nAAAV\n>env1\nAVAA\n' == again
    assert second == '>102\nCCCC\n>hit2\nCCCA\n'


def test_boltz_csv_follows_boltz_pairing_rules():
    paired = '>101\nAAAA\n>p1\nAAAV\n>p2\n----\n>p3\nAVAV\n'
    unpaired = '>101\nAAAA\n>u1\nAAVA\n'
    # Gap-only paired rows are dropped but keep their row index as the key; the query is
    # not repeated from the unpaired MSA.
    assert boltz_csv(paired, unpaired) == 'key,sequence\n0,AAAA\n1,AAAV\n3,AVAV\n-1,AAVA'
    assert boltz_csv('', unpaired) == 'key,sequence\n-1,AAAA\n-1,AAVA'


class FakeClient:
    def __init__(self):
        self.calls = []

    def query(self, sequences, pairing=False, label=''):
        self.calls.append((tuple(sequences), pairing))
        return [f'>101\n{s}\n>hit\n{s[::-1]}\n' for s in sequences]


def test_shared_sequences_are_searched_once(tmp_path):
    client = FakeClient()
    first = case_msas([('A', 'RECEPTORONE'), ('B', 'GPROTEIN')], client, tmp_path, 'one')
    case_msas([('A', 'RECEPTORTWO'), ('B', 'GPROTEIN')], client, tmp_path, 'two')
    assert client.calls == [(('RECEPTORONE', 'GPROTEIN'), False), (('RECEPTORONE', 'GPROTEIN'), True),
                            (('RECEPTORTWO',), False), (('RECEPTORTWO', 'GPROTEIN'), True)]
    assert first['chains']['B']['pairedMsa'].startswith('>101\nGPROTEIN')


def test_collected_msas_go_into_af3_and_boltz_inputs(tmp_path):
    fold_input = {'sequences': [{'protein': {'id': 'A', 'sequence': 'MKTA', 'unpairedMsa': None,
                                             'pairedMsa': None, 'templates': []}},
                                {'ligand': {'id': 'B', 'ccdCodes': ['SWO']}}]}
    msas = {'chains': {'A': {'sequence': 'MKTA', 'unpairedMsa': '>101\nMKTA\n>h\nMKTV\n', 'pairedMsa': ''}}}
    attach_msas(fold_input, msas)
    assert fold_input['sequences'][0]['protein']['unpairedMsa'].startswith('>101')
    result = boltz_input(fold_input, tmp_path / 'templates')
    csv_path = result['sequences'][0]['protein']['msa']
    assert open(csv_path).read() == 'key,sequence\n-1,MKTA\n-1,MKTV'
    with pytest.raises(ValueError, match='does not match'):
        attach_msas(fold_input, {'chains': {'A': {'sequence': 'MKTV', 'unpairedMsa': '', 'pairedMsa': ''}}})
