"""Draft cases for any GPCR from deposited mmCIF annotations.

For each structure file:

- **Receptor:** the one protein chain whose UniProt accession is annotated in UniProt
  as a G-protein coupled receptor (keyword KW-0297). Accessions come from the file's
  own UniProt mapping; UniProt is queried once per accession and cached.
- **G protein:** chains whose UniProt gene is a G-protein subunit (GNA*, GNB*, GNG*)
  or whose deposited name contains "guanine nucleotide-binding protein" (this also
  covers engineered mini-G proteins).
- **Ligands:** non-water small molecules, except common additives (lipids, sterols,
  detergents, ions, glycans, buffer molecules). Nucleotides become cofactors: kept in
  the prediction input but not scored. keep_ccd forces codes to count as ligands, e.g.
  a fatty acid that is the study ligand of a fatty-acid receptor.
- **Left out:** other proteins (antibodies, nanobodies, scFv16, BRIL, arrestins) unless
  include_auxiliary=True.

Files with no GPCR chain, or with two or more (dimers and larger receptor complexes),
are skipped with the reason; the run continues with the other files.
"""

import json
from pathlib import Path
import re

import requests

from .models import CaseSpec
from .structures import load_structure

GPCR_KEYWORD = 'KW-0297'
GPROTEIN_GENE = re.compile(r'^GN(A|B|G)[A-Z0-9]*$')

# CCD codes that are not study ligands: membrane lipids and sterols, detergents,
# glycans, ions, and crystallization or buffer molecules.
ADDITIVES = frozenset({
    # Sterols and lipids
    'CLR', 'Y01', 'CHD', 'OLA', 'OLB', 'OLC', 'OLE', 'PLM', 'MYR', 'STE', 'PAM', 'PEE', 'PCW',
    'POV', 'PEF', 'PGW', 'CDL', 'LPP', 'D10', 'D12', 'DD9', 'HEX', 'OCT', 'UND', 'TRD', 'R16', 'LFA',
    '1WV', 'P5S', 'PC1', 'PGT', 'MC3', 'SPH', 'C14',
    # Detergents
    'LMT', 'LMN', 'BOG', 'HTG', 'DMU', 'UMQ', 'LDA', 'SDS', 'CPS', 'DDQ', 'BNG', 'GDN', 'AV0', 'J40',
    'NG9', 'LMU',
    # Glycans
    'NAG', 'NDG', 'BMA', 'MAN', 'FUC', 'GAL', 'GLC', 'BGC', 'SIA', 'FUL', 'A2G',
    # Ions
    'NA', 'K', 'CL', 'MG', 'CA', 'ZN', 'MN', 'CU', 'FE', 'NI', 'CO', 'CD', 'IOD', 'BR', 'LI', 'RB', 'CS',
    # Buffers and crystallization reagents
    'SO4', 'PO4', 'ACT', 'GOL', 'EDO', 'PEG', 'PG4', '1PE', 'PGE', 'P6G', 'MPD', 'TRS', 'EPE', 'MES',
    'IMD', 'FMT', 'DMS', 'BME', 'CIT', 'TAR', 'MLI', 'NO3', 'SCN', 'UNX', 'UNL', 'HOH', 'DOD', 'ACE',
})
NUCLEOTIDES = frozenset({'GDP', 'GTP', 'GSP', 'GNP', 'GCP', 'ALF', 'AF3', 'BEF', 'ATP', 'ADP', 'ANP'})


class UniProtLookup:
    """UniProt keyword and gene lookup with a JSON cache (one query per accession, ever)."""

    def __init__(self, cache_path: Path | None = None, session=None):
        self.cache_path = Path(cache_path) if cache_path else None
        self.cache = json.loads(self.cache_path.read_text()) if self.cache_path and self.cache_path.exists() else {}
        self.session = session or requests.Session()

    def __call__(self, accession: str) -> dict:
        if accession not in self.cache:
            response = self.session.get(f'https://rest.uniprot.org/uniprotkb/{accession}',
                                        params={'format': 'json', 'fields': 'keyword,gene_primary,protein_name'},
                                        timeout=60)
            if response.status_code in (400, 404):
                info = {'found': False, 'keywords': [], 'gene': None, 'name': None}
            else:
                response.raise_for_status()
                entry = response.json()
                genes = entry.get('genes') or []
                description = entry.get('proteinDescription', {}).get('recommendedName', {})
                info = {'found': entry.get('entryType', '') != 'Inactive',
                        'keywords': [keyword['id'] for keyword in entry.get('keywords', [])],
                        'gene': (genes[0].get('geneName') or {}).get('value') if genes else None,
                        'name': (description.get('fullName') or {}).get('value')}
            self.cache[accession] = info
            if self.cache_path:
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                self.cache_path.write_text(json.dumps(self.cache, indent=2, sort_keys=True))
        return self.cache[accession]


def _uniprot_accessions(protein) -> list[str]:
    return sorted({accession for accession, _ in protein.reference_positions.values()} | set(protein.accessions))


def draft_case(path, uniprot, include_auxiliary=False, keep_ccd=frozenset()):
    """Return (CaseSpec, None) or (None, reason) for one structure file."""
    data = load_structure(path)
    receptors = []
    for protein in data.proteins.values():
        gpcr_accessions = [a for a in _uniprot_accessions(protein) if GPCR_KEYWORD in uniprot(a)['keywords']]
        if gpcr_accessions:
            receptors.append((protein, gpcr_accessions))
    if not receptors:
        return None, 'no GPCR chain (no chain maps to a UniProt entry annotated as a G-protein coupled receptor)'
    if len(receptors) > 1:
        chains = ', '.join(f'{p.chain_id} ({"/".join(a)})' for p, a in receptors)
        return None, f'{len(receptors)} receptor chains ({chains}): dimers and larger receptor complexes are skipped'
    receptor, accessions = receptors[0]
    if len(accessions) > 1:
        return None, f'receptor chain {receptor.chain_id} maps to several GPCRs ({", ".join(accessions)}), e.g. a chimera'

    def is_gprotein(protein):
        genes = [uniprot(a)['gene'] or '' for a in _uniprot_accessions(protein)]
        return (any(GPROTEIN_GENE.match(gene) for gene in genes)
                or 'guanine nucleotide-binding protein' in protein.description.lower())

    others = [p for p in data.proteins.values() if p.chain_id != receptor.chain_id]
    gproteins = tuple(p.chain_id for p in others if is_gprotein(p))
    auxiliary = tuple(p.chain_id for p in others if p.chain_id not in gproteins) if include_auxiliary else ()
    def is_ligand(ccd):
        return ccd in keep_ccd or (ccd not in ADDITIVES and ccd not in NUCLEOTIDES)

    ligands = tuple(key for key, ligand in data.ligands.items() if is_ligand(ligand.ccd))
    cofactors = tuple(key for key, ligand in data.ligands.items()
                      if not is_ligand(ligand.ccd) and ligand.ccd in NUCLEOTIDES)
    info = uniprot(accessions[0])
    name = info['gene'] or info['name'] or receptor.description
    return CaseSpec(Path(path), receptor.chain_id, ligands, gproteins, auxiliary, cofactors,
                    receptor_name=name, receptor_accessions=(accessions[0],)), None


def draft_cases(paths, include_auxiliary=False, cache_dir=None, uniprot=None, keep_ccd=()):
    """Draft cases for any GPCR. Returns (cases, skipped), skipped = [(path, reason)]."""
    uniprot = uniprot or UniProtLookup(Path(cache_dir) / 'uniprot.json' if cache_dir else None)
    keep_ccd = frozenset(code.upper() for code in keep_ccd)
    cases, skipped = [], []
    for path in paths:
        case, reason = draft_case(path, uniprot, include_auxiliary, keep_ccd)
        if case is None:
            skipped.append((str(path), reason))
        else:
            cases.append(case)
    return cases, skipped


def print_draft(cases, skipped):
    """Show the drafted cases and the skipped files before any prediction."""
    for index, case in enumerate(cases):
        print(f'{index}: {Path(case.structure).name}  receptor {case.receptor_name} ({case.receptor_accessions[0]}) '
              f'chain {case.receptor_chain}; G protein {", ".join(case.gprotein_chains) or "none"}; '
              f'ligands {", ".join(case.ligand_ids) or "none"}'
              + (f'; cofactors {", ".join(case.cofactor_ids)}' if case.cofactor_ids else '')
              + (f'; auxiliary {", ".join(case.auxiliary_chains)}' if case.auxiliary_chains else ''), flush=True)
    for path, reason in skipped:
        print(f'SKIPPED {Path(path).name}: {reason}', flush=True)
