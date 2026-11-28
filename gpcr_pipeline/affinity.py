"""PRODIGY evaluation of the receptor against the selected G-protein group."""

from pathlib import Path

import gemmi

from .metrics import natural_positions, protein_atom_pairs


def write_affinity_pair(case, prediction, output_dir, receptor_accessions):
    """Use the same resolved heavy atoms in both inputs; omit other molecules.

    The receptor contributes natural residues only; tags and fusion proteins are omitted.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    selections = (case.spec.receptor_chain, *case.spec.gprotein_chains)
    if len(selections) > 26:
        raise ValueError('PRODIGY PDB export supports up to 26 selected protein chains.')
    structures = [gemmi.Structure(), gemmi.Structure()]
    models = [gemmi.Model('1'), gemmi.Model('1')]
    atom_count = 0
    for index, original in enumerate(selections):
        reference = case.reference.proteins[original]
        predicted = prediction.proteins[case.protein_map[original]]
        pairs = protein_atom_pairs(reference, predicted)
        if original == case.spec.receptor_chain:
            natural = natural_positions(reference, receptor_accessions)
            pairs = [pair for pair in pairs if pair[0] in natural]
        residues = [{}, {}]
        chains = [gemmi.Chain(chr(65 + index)), gemmi.Chain(chr(65 + index))]
        for position, name, ref_atom, pred_atom in pairs:
            residue_name = reference.residue_names[position]
            if not gemmi.find_tabulated_residue(residue_name).is_standard():
                raise ValueError(f'PRODIGY supports standard amino acids only: {original}:{position} {residue_name}')
            for side, source in enumerate((ref_atom, pred_atom)):
                if position not in residues[side]:
                    residue = gemmi.Residue()
                    residue.name = residue_name
                    residue.seqid = gemmi.SeqId(position, ' ')
                    residue.het_flag = 'A'
                    residues[side][position] = residue
                atom = gemmi.Atom()
                atom.name, atom.element = name, gemmi.Element(source.element)
                atom.pos, atom.occ = gemmi.Position(*source.xyz), 1.0
                residues[side][position].add_atom(atom)
            atom_count += 1
        for side in (0, 1):
            for residue in residues[side].values():
                chains[side].add_residue(residue)
            models[side].add_chain(chains[side])
    paths = []
    for structure, model, filename in zip(structures, models, ('experimental.pdb', 'predicted.pdb')):
        structure.add_model(model)
        path = output_dir / filename
        structure.write_pdb(str(path))
        paths.append(path)
    partners = tuple(chr(65 + i) for i in range(1, len(selections)))
    return paths[0], paths[1], 'A', partners, atom_count


class ProdigyAffinity:
    def __init__(self, temperature_c=25.0):
        self.temperature_c = temperature_c

    def estimate(self, structure: Path, receptor: str, partners: tuple[str, ...]) -> dict:
        if not partners:
            raise ValueError('PRODIGY requires a protein partner.')
        from prodigy_prot.modules.parsers import parse_structure
        from prodigy_prot.modules.prodigy import Prodigy

        models, _, _ = parse_structure(str(structure))
        if len(models) != 1:
            raise ValueError('Expected one model in the prepared PRODIGY input.')
        estimator = Prodigy(models[0], name=structure.stem,
                            selection=[receptor, ','.join(partners)], temp=self.temperature_c)
        estimator.predict()
        result = estimator.as_dict()
        result['method'] = 'PRODIGY'
        result['energy_unit'] = 'kcal/mol'
        return result
