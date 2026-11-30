"""Automatic case drafting for any GPCR, with a stand-in UniProt lookup."""

from types import SimpleNamespace

from gpcr_pipeline import drafting
from gpcr_pipeline.drafting import UniProtLookup, draft_cases

GPCR = {'found': True, 'keywords': ['KW-0297'], 'gene': 'TESTR1', 'name': 'Test receptor'}
GBETA = {'found': True, 'keywords': [], 'gene': 'GNB1', 'name': 'Guanine nucleotide-binding protein beta'}


def lookup(table):
    return lambda accession: table.get(accession, {'found': False, 'keywords': [], 'gene': None, 'name': None})


def test_receptor_gprotein_and_ligand_are_drafted(structure_factory):
    path = structure_factory('complex.cif')
    cases, skipped = draft_cases([path], uniprot=lookup({'P12345': GPCR, 'Q99999': GBETA}))
    assert skipped == []
    case = cases[0]
    assert (case.receptor_chain, case.gprotein_chains, case.ligand_ids) == ('A', ('B',), ('C:LIG:401',))
    assert case.receptor_accessions == ('P12345',) and case.receptor_name == 'TESTR1'
    assert case.auxiliary_chains == ()


def test_dimers_and_files_without_gpcr_are_skipped(structure_factory):
    path = structure_factory('complex.cif')
    _, skipped = draft_cases([path], uniprot=lookup({'P12345': GPCR, 'Q99999': GPCR}))
    assert 'receptor chains' in skipped[0][1]
    _, skipped = draft_cases([path], uniprot=lookup({}))
    assert 'no GPCR chain' in skipped[0][1]


def test_additives_are_not_ligands_unless_kept(structure_factory, monkeypatch):
    path = structure_factory('complex.cif')
    monkeypatch.setattr(drafting, 'ADDITIVES', frozenset({'LIG'}))
    table = lookup({'P12345': GPCR, 'Q99999': GBETA})
    assert draft_cases([path], uniprot=table)[0][0].ligand_ids == ()
    assert draft_cases([path], uniprot=table, keep_ccd=['lig'])[0][0].ligand_ids == ('C:LIG:401',)


def test_uniprot_lookup_reads_keywords_and_gene_and_caches(tmp_path):
    calls = []

    class Session:
        def get(self, url, params, timeout):
            calls.append(url)
            return SimpleNamespace(status_code=200, raise_for_status=lambda: None, json=lambda: {
                'entryType': 'UniProtKB reviewed (Swiss-Prot)',
                'keywords': [{'id': 'KW-0297', 'name': 'G-protein coupled receptor'}],
                'genes': [{'geneName': {'value': 'GPR84'}}],
                'proteinDescription': {'recommendedName': {'fullName': {'value': 'G-protein coupled receptor 84'}}}})

    cache = tmp_path / 'uniprot.json'
    info = UniProtLookup(cache, Session())('Q9NQS5')
    assert info == {'found': True, 'keywords': ['KW-0297'], 'gene': 'GPR84', 'name': 'G-protein coupled receptor 84'}
    assert UniProtLookup(cache, Session())('Q9NQS5') == info and len(calls) == 1  # Second lookup from cache.
