"""Data exchanged between input, prediction, and analysis modules."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np


@dataclass
class Atom:
    name: str
    element: str
    xyz: np.ndarray


@dataclass
class Protein:
    chain_id: str  # mmCIF label_asym_id, not author chain ID.
    author_chain_id: str
    entity_id: str
    description: str
    sequence: str
    monomers: list[str]
    residues: dict[int, dict[str, Atom]]  # One-based full-sequence position.
    residue_names: dict[int, str]
    accessions: tuple[str, ...] = ()
    # Full-sequence position -> (UniProt accession, UniProt position); natural residues only.
    reference_positions: dict[int, tuple[str, int]] = field(default_factory=dict)


@dataclass
class Ligand:
    key: str
    chain_id: str
    ccd: str
    atoms: dict[str, Atom]
    name: str | None = None


@dataclass
class StructureData:
    path: Path
    entry_id: str
    proteins: dict[str, Protein]
    ligands: dict[str, Ligand]
    water_present: bool = False
    revision_history: dict[str, list] = field(default_factory=dict)


@dataclass(frozen=True)
class CaseSpec:
    structure: Path
    receptor_chain: str
    ligand_ids: tuple[str, ...] = ()
    gprotein_chains: tuple[str, ...] = ()
    auxiliary_chains: tuple[str, ...] = ()
    cofactor_ids: tuple[str, ...] = ()
    receptor_name: str | None = None
    case_id: str | None = None
    receptor_accessions: tuple[str, ...] = ()


@dataclass(frozen=True)
class PipelineSettings:
    output_dir: Path = Path("results")
    cache_dir: Path = Path(".cache")
    seeds: tuple[int, ...] = (1,)
    num_recycles: int = 10
    num_diffusion_samples: int = 2
    max_templates: int = 0  # 0 = no templates (de novo-like prediction); >0 enables PDB template search.
    max_template_date: str | None = None
    excluded_template_ids: tuple[str, ...] = ()
    temperature_c: float = 25.0
    backbone_atoms: tuple[str, ...] = ("N", "CA", "C", "O")
    interface_cutoff: float = 10.0  # Å, receptor heavy atom to G-protein heavy atom.
    interface_consensus: float = 0.8  # Fraction of G-protein-bound structures in the receptor batch.
    pair_transition_shard_size: int = 512
    pair_attention_chunk_size: int = 64
    gpu_memory_fraction: float = 0.95
    af3_attention: str = 'auto'  # 'auto': flash attention (triton) on A100/H100, XLA elsewhere.
    boltz_model: str = 'boltz1'  # 'boltz1' or 'boltz2'; both come from the same Boltz package.
    boltz_msa_rows: int = 1024  # MSA rows per Boltz trunk pass; AF3 uses 1024 (num_msa).
    # Highest-ranked templates per chain given to Boltz-2 (AF3 gets max_templates per chain).
    boltz_templates_per_chain: int = 1


@dataclass
class PreparedCase:
    spec: CaseSpec
    reference: StructureData
    job_name: str
    fold_input: dict
    protein_map: dict[str, str]  # Experimental label chain -> AF3 chain.
    ligand_map: dict[str, str]  # Experimental ligand key -> AF3 chain.
    template_audit: list[dict] = field(default_factory=list)


@dataclass
class Prediction:
    structure: Path
    ranking_score: float
    seed: int
    sample: int
    summary: dict


class Predictor(Protocol):
    name: str

    def predict(self, case: PreparedCase, output_dir: Path) -> Prediction: ...


class AffinityEstimator(Protocol):
    def estimate(self, structure: Path, receptor: str, partners: tuple[str, ...]) -> dict: ...
