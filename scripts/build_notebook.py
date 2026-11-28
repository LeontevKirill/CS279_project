"""Build the Colab entry point from small, readable Python cells."""

import json
from pathlib import Path
from textwrap import dedent


def cell(kind, identifier, source):
    result = {'cell_type': kind, 'metadata': {'id': identifier},
              'source': dedent(source).strip().splitlines(keepends=True)}
    if kind == 'code':
        result.update(execution_count=None, outputs=[])
    return result


def build():
    notebook_path = Path(__file__).resolve().parents[1] / 'CS279_Project.ipynb'
    notebook = json.loads(notebook_path.read_text(encoding='utf-8'))
    intro = next(c for c in notebook['cells'] if c['cell_type'] == 'markdown'
                 and ''.join(c['source']).startswith('# AlphaFold 3'))
    cells = [notebook['cells'][0], intro]

    def section(identifier, title, source, description=''):
        cells.append(cell('markdown', identifier + '-heading', f'## {title}\n\n{description}'))
        cells.append(cell('code', identifier, source))

    cells.append(cell('markdown', 'pipeline-description', '''
        Select experimental structures from your PC. Each case produces an Experiment row, an AF3 row, and a Boltz row (Boltz-1 by default).
        Both predictors use MSAs and, by default, no structural templates (`max_templates=0`), to approximate prediction
        without known related structures. With templates enabled, every PDB entry containing the same receptor is
        excluded from template search. Each predictor's own confidence score selects its prediction: AF3
        `ranking_score` and Boltz `confidence_score`.

        Protein RMSDs use backbone atoms (N, CA, C, O). Ligand RMSDs use observed heavy atoms matched by CCD atom name.
        G-protein and ligand placement use the receptor alignment without a second fit.
        Interface RMSDs use the receptor batch's consensus G-protein interface (natural receptor residues, UniProt numbering).
        All RMSDs are in angstroms. PRODIGY values are estimates in kcal/mol.
    '''))
    section('load-code', 'Load pipeline code and analysis dependencies', '''
        from pathlib import Path
        import os
        import subprocess
        import sys

        REPOSITORY_URL = "https://github.com/LeontevKirill/CS279_project.git"
        PROJECT_DIR = Path("/content/CS279_project")
        if not (PROJECT_DIR / ".git").exists():
            subprocess.run(["git", "clone", REPOSITORY_URL, str(PROJECT_DIR)], check=True)
        else:
            subprocess.run(["git", "-C", str(PROJECT_DIR), "pull", "--ff-only"], check=True)
        os.chdir(PROJECT_DIR)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", ".[affinity]"], check=True)
        if str(PROJECT_DIR) not in sys.path:
            sys.path.insert(0, str(PROJECT_DIR))
        print("Pipeline code:", subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())
    ''')
    section('install', 'Install AlphaFold 3 dependencies and weights', '''
        from gpcr_pipeline.setup_af3 import install

        RUNTIME_DIR = PROJECT_DIR / "af3_runtime"
        WEIGHTS_DIR = PROJECT_DIR / "af3_native_weights"
        install(RUNTIME_DIR, WEIGHTS_DIR)
    ''')
    section('install-boltz', 'Install Boltz', '''
        from gpcr_pipeline import setup_boltz

        BOLTZ_ENV = PROJECT_DIR / "boltz_env"
        setup_boltz.install(BOLTZ_ENV)
    ''', '''Boltz 2.2.1 requires Python 3.12 or older, so it is installed in a separate Python 3.12 environment.
The pipeline runs it as a separate program. Model weights download on the first prediction.''')
    section('choose-files', 'Choose experimental structure files from your PC', '''
        from google.colab import files
        from gpcr_pipeline import inspect_files

        INPUT_DIR = PROJECT_DIR / "inputs"
        INPUT_DIR.mkdir(exist_ok=True)
        os.chdir(INPUT_DIR)
        try:
            uploaded = files.upload()
        finally:
            os.chdir(PROJECT_DIR)
        selected_files = [INPUT_DIR / Path(name).name for name in uploaded]
        if not selected_files:
            raise ValueError("Choose at least one experimental structure file.")
        inspect_files(selected_files)
    ''')
    section('cases', 'Select the receptor, ligands, and G-protein chains', '''
        from gpcr_pipeline import CaseSpec
        from gpcr_pipeline.inputs import draft_gpr84_cases

        cases = draft_gpr84_cases(selected_files)
        for index, case in enumerate(cases):
            print(index, case)

        # Example: an explicit case for the deposited 8J19 mmCIF.
        # cases = [CaseSpec(
        #     structure=INPUT_DIR / "8J19.cif",
        #     receptor_chain="A",
        #     receptor_name="GPR84",
        #     receptor_accessions=("Q9NQS5",),
        #     ligand_ids=("F:SWO:401",),
        #     gprotein_chains=("B", "C", "E"),
        #     auxiliary_chains=("D",),
        # )]
        # Use dataclasses.replace(cases[index], ...) to change one drafted case.
        # Empty ligand_ids or gprotein_chains produces null for that absent molecule.
    ''', '''The case draft identifies the GPR84 receptor and G-protein subunits from deposited entity annotations.
Other proteins, such as stabilizing antibodies, are left out of the prediction;
use `draft_gpr84_cases(selected_files, include_auxiliary=True)` to include them.
Review or edit these Python case definitions before running the prediction cell.

The draft includes every non-water small molecule as a ligand. Move cholesterol, ions, and other cofactors
to `cofactor_ids` if they are not study ligands. Auxiliary proteins and cofactors remain in the AF3 input,
but are excluded from the reported RMSDs and the PRODIGY interface.

Use mmCIF label chain IDs printed above. For another receptor, supply explicit `CaseSpec` objects.
PDB files must include SEQRES records; deposited mmCIF files are preferred.''')
    section('settings', 'Prediction settings', '''
        from datetime import datetime, timezone
        from gpcr_pipeline import PipelineSettings

        settings = PipelineSettings(
            output_dir=PROJECT_DIR / "results" / datetime.now(timezone.utc).strftime("run_%Y%m%d_%H%M%S"),
            cache_dir=PROJECT_DIR / ".cache",
            seeds=(1,),
            num_recycles=10,
            num_diffusion_samples=2,
            pair_transition_shard_size=512,
            pair_attention_chunk_size=64,
            gpu_memory_fraction=0.95,
            boltz_model="boltz1",  # or "boltz2"
            boltz_msa_rows=1024,
            boltz_templates_per_chain=1,
            max_templates=0,  # 0 = no templates; set e.g. 4 to enable PDB template search.
            max_template_date=None,
            excluded_template_ids=(),
            temperature_c=25.0,
            interface_cutoff=10.0,
            interface_consensus=0.8,
        )
        # Cases with the same receptor UniProt accession form one receptor batch. Its G-protein
        # interface comes from all G-protein-bound cases in the batch and is scored in every case.
        # With templates enabled, every PDB entry containing the same receptor is excluded automatically.
        # The GPR84 draft uses UniProt accession Q9NQS5.
        # Add other benchmark PDB IDs to excluded_template_ids if needed.
        # Set max_template_date="YYYY-MM-DD" to add a template release cutoff.
    ''')
    section('run', 'Run AlphaFold 3 and Boltz and compute RMSD and PRODIGY scores', '''
        from gpcr_pipeline.af3 import AlphaFold3
        from gpcr_pipeline.boltz import Boltz
        from gpcr_pipeline.pipeline import run_pipeline

        predictors = [AlphaFold3(RUNTIME_DIR, WEIGHTS_DIR, settings), Boltz(BOLTZ_ENV, settings)]
        # Remove a predictor from the list to run only the other one.
        rows = run_pipeline(cases, predictors, settings)
        print("Saved results:", settings.output_dir)
    ''')
    section('dataset', 'Dataset', '''
        import pandas as pd

        dataset = pd.DataFrame(rows)
        display(dataset)
        print("CSV:", settings.output_dir / "dataset.csv")
        print("JSON:", settings.output_dir / "dataset.json")
    ''')
    section('archive', 'Save results archive', '''
        import shutil

        archive_path = shutil.make_archive(
            str(settings.output_dir), "zip",
            root_dir=settings.output_dir.parent,
            base_dir=settings.output_dir.name,
        )
        print("Results archive:", archive_path)
        # Download when needed:
        # files.download(archive_path)
    ''')
    notebook['cells'] = cells
    notebook_path.write_text(json.dumps(notebook, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    build()
