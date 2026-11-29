"""Explicit molecule selection and AF3 JSON construction."""

import hashlib
import re
from pathlib import Path

import gemmi

from .models import CaseSpec, PipelineSettings, PreparedCase
from .structures import load_structure


def draft_gpr84_cases(paths, include_auxiliary=False):
    """Draft editable cases from deposited GPR84 entity annotations.

    All non-water small molecules are included as ligands in the draft. Move
    salts/lipids/nucleotides to cofactor_ids when they are not study ligands.
    Other proteins (e.g. stabilizing scFv16, Fabs, separate BRIL chains) are left
    out of the prediction; include_auxiliary=True adds them as auxiliary chains.
    """
    cases = []
    for path in paths:
        data = load_structure(path)
        receptors = [p.chain_id for p in data.proteins.values()
                     if 'Q9NQS5' in p.accessions or 'receptor 84' in p.description.lower()]
        if len(receptors) != 1:
            raise ValueError(f'{path}: cannot identify exactly one GPR84 chain. Use an explicit CaseSpec.')
        partners = tuple(p.chain_id for p in data.proteins.values()
                         if p.chain_id != receptors[0]
                         and 'guanine nucleotide-binding protein' in p.description.lower())
        auxiliaries = (tuple(c for c in data.proteins if c not in (receptors[0], *partners))
                       if include_auxiliary else ())
        cases.append(CaseSpec(Path(path), receptors[0], tuple(data.ligands), partners, auxiliaries,
                              receptor_name='GPR84', receptor_accessions=('Q9NQS5',)))
    return cases


def chain_identifier(index):
    # A..Z, AA..AZ, BA..; AF3 requires upper-case identifiers.
    result = ''
    index += 1
    while index:
        index, digit = divmod(index - 1, 26)
        result = chr(65 + digit) + result
    return result


def case_job_name(spec: CaseSpec, data) -> str:
    """Case identifier used for folders and dataset rows: case_id, or entry ID plus file hash."""
    name = spec.case_id or f'{data.entry_id}_{hashlib.sha256(data.path.read_bytes()).hexdigest()[:8]}'
    return re.sub(r'[^a-z0-9_]', '_', name.lower())


def prepare_case(spec: CaseSpec, settings: PipelineSettings, template_search) -> PreparedCase:
    data = load_structure(spec.structure)
    protein_ids = (spec.receptor_chain, *spec.gprotein_chains, *spec.auxiliary_chains)
    molecule_ids = (*spec.ligand_ids, *spec.cofactor_ids)
    if len(set(protein_ids)) != len(protein_ids) or len(set(molecule_ids)) != len(molecule_ids):
        raise ValueError('Molecule selections overlap. Assign each chain or ligand one role.')
    if not set(protein_ids) <= data.proteins.keys() or not set(molecule_ids) <= data.ligands.keys():
        raise ValueError(f'Unknown chain or ligand in {spec}. Run inspect_files to get identifiers.')
    if not settings.seeds or any(seed < 0 for seed in settings.seeds):
        raise ValueError('Provide one or more non-negative integer model seeds.')
    protein_map, ligand_map, sequences, audit = {}, {}, [], []
    for original in protein_ids:
        protein = data.proteins[original]
        identifier = chain_identifier(len(sequences))
        protein_map[original] = identifier
        # No template search means no templates: AF3 gets an explicit empty list.
        templates, records = template_search.find(protein) if template_search is not None else ([], [])
        audit.append({'query_chain': original, 'templates': records})
        modifications = [{'ptmType': name, 'ptmPosition': position}
                         for position, name in enumerate(protein.monomers, 1)
                         if not gemmi.find_tabulated_residue(name).is_standard()]
        entity = {'id': identifier, 'sequence': protein.sequence,
                  'unpairedMsa': None, 'pairedMsa': None, 'templates': templates}
        if modifications:
            entity['modifications'] = modifications
        sequences.append({'protein': entity})
    for original in molecule_ids:
        ligand = data.ligands[original]
        identifier = chain_identifier(len(sequences))
        ligand_map[original] = identifier
        sequences.append({'ligand': {'id': identifier, 'ccdCodes': [ligand.ccd]}})
    name = case_job_name(spec, data)
    fold_input = {'name': name, 'sequences': sequences, 'modelSeeds': list(settings.seeds),
                  'dialect': 'alphafold3', 'version': 3}
    return PreparedCase(spec, data, name, fold_input, protein_map, ligand_map, audit)
