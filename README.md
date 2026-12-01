# CS279 Project

Predict experimental GPCR complexes with AlphaFold 3 and Boltz (Boltz-1 by default) and compare
their structures. The initial receptor is GPR84.

[Open the notebook in Colab](https://colab.research.google.com/github/LeontevKirill/CS279_project/blob/main/CS279_Project.ipynb)

## Run in Colab

1. Open `CS279_Project.ipynb` and select a GPU runtime with Python 3.13.
2. Run **Load pipeline code and analysis dependencies**. This gets the current
   repository code and installs the analysis package and PRODIGY.
3. Run **Install AlphaFold 3 dependencies and weights**. This uses the class
   notebook's `sokrypton/alphafold3` build, version 3.1.5, with official AF3 weights.
4. Run **Install Boltz**. Boltz 2.2.1 requires Python 3.12 or older, so it is
   installed with `uv` in a separate Python 3.12 environment (`boltz_env`). Boltz
   model weights download to the cache folder on the first prediction.
5. Run **Choose experimental structure files from your PC** and select `.cif`,
   `.mmcif`, or `.pdb` files. PDB files must contain full SEQRES records. The
   pipeline uses the first coordinate model and the deposited coordinate assembly;
   it does not generate symmetry mates or choose a biological assembly.
6. Run **Select the receptor, ligands, and G-protein chains**. The GPR84 helper
   drafts case definitions from entity annotations. Edit these Python definitions
   as needed. Chain IDs are mmCIF **label IDs**, which can differ from author IDs.
7. Set seeds, samples, templates, exclusions, and output directory in Python.
8. Run **Run AlphaFold 3 and Boltz and compute RMSD and PRODIGY scores**. Each
   case runs AF3, then Boltz. Remove a predictor from the `predictors` list to
   run only the other. The last cells display the dataset and create a results ZIP file.

The code remains in normal Python modules under `gpcr_pipeline/`. The notebook
provides file upload, settings, and execution. After pulling changes into an
already running Colab session, restart the session before importing changed modules.

## Benchmark set and MSAs collected ahead of time

`benchmark/gpcr_benchmark.csv` lists 19 human GPCRs whose first structure was published
after 2023-06-01 (after the AF3 and Boltz-2 training cutoffs), each with one
receptor + G protein + small-molecule ligand structure and one ligand-free structure
(receptor + G protein, or receptor only). P2RY2's ligand is ATP: run with `--keep-ligand ATP`.
OR52E4 was dropped: its structures are an engineered consensus receptor with no UniProt entry.

MSAs come from the public ColabFold server, which can be slow. They can be collected in
advance on any computer with internet (e.g. overnight on your PC), so that GPU time is
not spent waiting:

```text
python -m pip install -e .                                   # once, Python 3.12 or newer
python scripts/download_structures.py                        # -> benchmark/structures/
python scripts/collect_msas.py benchmark/structures --out msas --keep-ligand ATP
python scripts/runpod.py run benchmark/structures --msas msas --keep-ligand ATP --host <ip> --port <port>
```

`collect_msas.py` drafts the cases exactly like `prepare` (pass the same
`--include-auxiliary`, `--keep-ligand`, or `--cases-json` options as for the run),
queries the server once per structure (unpaired mode `env`, paired mode
`pairgreedy-env`, the same requests AF3 and Boltz send themselves), a few structures at a
time, and writes `msas/<case id>.json`. It reports each request's status, gives up a
request after `--timeout-hours` (3 h), and skips structures already collected, so it
can be restarted. Sequences shared between structures (the same G protein) are searched
once (`msas/.cache`). With `--msas`, `farmshare.py`/`runpod.py` upload the folder and
`prepare` copies the matching files into the run. AF3 receives the A3M text as its
input MSAs (no server query); Boltz receives the same alignments converted with Boltz's
own rules (paired rows keyed by row, unpaired rows `-1`) and does not query the server.
Cases without a collected file query the server as before; `prepare` prints how many
have one.

## Run on FarmShare (command line)

The same pipeline runs on Stanford's FarmShare cluster without the notebook, as
Slurm jobs: **each structure is predicted by each predictor in its own GPU job**
(AF3 and Boltz are separate jobs), and **one analysis job** at the end builds a
single table. FarmShare is for coursework and unsponsored
research and needs a full-service SUNet ID.

`scripts/run_pipeline.py` has three steps:

| Step | Where | What it does |
| --- | --- | --- |
| `prepare` | login node, seconds | Drafts and validates the cases, writes the case inputs and `<run>/run_config.json` with one numbered task per structure and predictor. |
| `predict --index i` | GPU job per task | Runs task `i`: one structure with one predictor; skipped if that predictor already finished. |
| `analyze` | CPU job, minutes | Defines the receptor-batch interfaces from all experimental structures, scores every finished case, writes `dataset.csv`/`dataset.json`, `run_manifest.json`, `structures/`, and a zip. |

Predictions are independent of each other and of the interface definition, so they
run in parallel and in any order. A failed case does not stop the others; analysis
lists incomplete and failed cases in `run_manifest.json` and its log. Analysis can
be rerun at any time, for example after resubmitting failed cases, without
repeating predictions.

**From your PC in one command** (after the one-time setup in steps 1-2):

```text
python scripts/farmshare.py run 8J19.cif 9WIJ.cif --user sunetid
python scripts/farmshare.py run inputs/*.cif --user sunetid --boltz-model boltz2
```

This uploads the structures, submits the jobs (step 4), waits until the analysis
finishes while printing progress, and downloads `results/<run>_results.zip` with
`dataset.csv`, `dataset.json`, `run_manifest.json`, and `structures/` (each
predictor's selected model and the experimental file per case). It uses one SSH
connection, so you sign in once (SUNet password and Duo); keep the window open.
Unknown options are passed to `prepare`. `--full` downloads the full archive with
all model outputs instead. If the connection drops, the jobs keep running and
`python scripts/farmshare.py fetch <run name> --user sunetid` waits and downloads
later. If sign-in prompts misbehave in your terminal, add `--scp` (three
connections, three sign-ins). It needs only Python and the OpenSSH client, which is
built into Windows 10/11, macOS, and Linux.

The steps it automates, for running by hand on FarmShare:

1. **Log in** (SUNet password and Duo), or open a shell in FarmShare OnDemand:
   ```text
   ssh sunetid@login.farmshare.stanford.edu
   git clone https://github.com/LeontevKirill/CS279_project.git ~/CS279_project
   ```
2. **One-time setup** (environments, weights, and caches go to
   `/scratch/users/$USER/cs279`; scratch files untouched for 90 days are purged,
   so rerun the setup job if that happens):
   ```text
   cd ~/CS279_project && sbatch farmshare/setup.sbatch
   squeue -u $USER
   ```
3. **Copy input structures** from your PC (PowerShell, macOS, or Linux terminal):
   ```text
   scp *.cif sunetid@login.farmshare.stanford.edu:~/CS279_project/inputs/
   ```
4. **Submit** from the project folder on a login node:
   ```text
   cd ~/CS279_project && git pull
   bash farmshare/submit.sh
   bash farmshare/submit.sh --predictors boltz --boltz-model boltz2   # options
   ```
   This prepares a run in `~/CS279_results/run_<timestamp>/`, submits one predict
   job per structure and predictor (at most `MAX_PARALLEL=4` at once, which also limits load on
   the shared ColabFold MSA server), and an analyze job that starts after all
   predict jobs end. Logs go to `~/CS279_project/logs/`. Prepare options:
   `--predictors af3 boltz`, `--seeds`, `--recycles`, `--samples`,
   `--max-templates`, `--boltz-model`, `--include-auxiliary`, `--keep-ligand`,
   `--cases-json` (explicit cases instead of the automatic draft); see
   `python scripts/run_pipeline.py prepare --help`. Each predict job may run up to
   1 hour (`PREDICT_TIME=02:00:00 bash farmshare/submit.sh` to change it); shorter
   limits start sooner because Slurm can fit them into gaps. The GPU partition allows
   up to 2 days.
5. **Rerun failed tasks and the analysis** (from the project folder; the analysis
   log prints the exact `--array` list of missing tasks):
   ```text
   sbatch --array=3,7 farmshare/predict.sbatch ~/CS279_results/run_<timestamp>
   sbatch farmshare/analyze.sbatch ~/CS279_results/run_<timestamp>
   ```
6. **Get the results back.** The run folder holds `dataset.csv`, `dataset.json`,
   `run_manifest.json`, `structures/` (`<case>_<predictor>.cif` and
   `<case>_experimental.cif`), and `cases/` with all predictor outputs and audits;
   `run_<timestamp>_results.zip` (dataset and structures) and `run_<timestamp>.zip`
   (everything) are next to it:
   ```text
   scp sunetid@login.farmshare.stanford.edu:~/CS279_results/run_<timestamp>.zip .
   ```
   The OnDemand Files app can also download it.

## Run on RunPod (rented GPU, command line)

The same pipeline runs on a rented GPU pod without a queue. `scripts/runpod.py` runs on
your PC: it uploads the structures, starts the run on the pod in the background, shows
progress, and downloads the results zip. On the pod, `scripts/run_local.py` runs
prepare, every prediction task (one structure with one predictor) with one task per GPU
at a time, then the analysis and zips. Sign-in uses an SSH key, with no password or Duo.

**Storage on the pod.** Code and Python environments go to the container disk
(`/root`), because environments need executable permissions and RunPod network volumes
may not allow `chmod`. They are rebuilt automatically on a fresh pod (about 15-20
minutes, once per pod). Weights, caches, inputs, and results go to the persistent volume
(`/workspace`), so the large weight downloads happen once and results survive stopping
the pod. Setup and pipeline file copies do not need `chmod` on the volume.

1. **SSH key** (once, on your PC): `ssh-keygen -t ed25519`, then add the contents of
   `%USERPROFILE%\.ssh\id_ed25519.pub` in the RunPod console under Credentials (SSH
   public keys) before creating the pod, or as the pod's `PUBLIC_KEY` environment variable.
2. **Pod:** deploy a GPU pod (A100 80 GB for cost, H100 for speed) from a RunPod PyTorch
   template, with a container disk of at least 60 GB and a volume (pod volume or network
   volume, about 100 GB) at `/workspace`. In the console, Connect must show "SSH over
   exposed TCP" (an IP address and a port); this needs a public IP (Secure Cloud, or the
   Public IP filter on Community Cloud).
3. **Run from your PC** (project folder):
   ```text
   python scripts/runpod.py run path\to\*.cif --host <ip> --port <port>
   python scripts/runpod.py run path\to\*.cif --host <ip> --port <port> --boltz-model boltz2
   ```
   On a fresh pod the log first shows the environment setup, then one line per finished
   or failed task, then the download of `results\<run>_results.zip`. Options it does not
   know go to `prepare`, as for FarmShare. If the window closes, the run continues;
   `python scripts/runpod.py fetch <run> --host <ip> --port <port>` waits and downloads.
   Running `run` again with `--name <run>` resumes a run: finished tasks are skipped and
   failed ones are retried.
4. **Stop the pod** in the RunPod console when done; it bills while running.

A pod with several GPUs runs that many tasks at once. On A100 and H100 GPUs, AF3 uses
its flash attention (`af3_attention="auto"`) and Boltz uses its cuEquivariance kernels;
other GPUs use the plain implementations. Results are the same up to rounding. The setup
steps are shared with FarmShare in `scripts/setup_environment.sh` (`ENV_DIR` for
environments, `DATA_DIR` for weights and caches; on FarmShare both are the scratch folder).

## GPU memory

Three settings bound AF3 memory use. They use AF3's native sharding, chunking,
and allocator options; model weights, MSAs, templates, molecules, recycles, and
diffusion samples are unchanged, and the computed values are the same.

- `pair_transition_shard_size=512` splits AF3 pair transitions into blocks of up
  to 512 rows. For a 1,536-token input, this splits the operation that requested
  a 9 GiB temporary array into three blocks of approximately 3 GiB.
- `pair_attention_chunk_size=64` processes triangle attention 64 rows at a time
  for inputs up to 1,536 tokens, instead of AF3's 128. At 1,536 tokens each
  128-row chunk needs a 4.5 GiB attention-logit array; 64 rows halve it. Larger
  inputs keep AF3's own 32-row chunks. Each chunk still fills the GPU, so the
  expected speed cost is small.
- `gpu_memory_fraction=0.95` sets `XLA_CLIENT_MEM_FRACTION` for the AF3 process,
  as in AF3's official container. JAX otherwise reserves 75% of GPU memory,
  about 11 GiB on a 15 GiB T4. This has no speed cost.

An 8J19 run (about 1,460 tokens, padded to 1,536) on a T4 previously needed
about 15.3 GiB and failed. The first two settings target the two largest
temporary arrays, and the third increases usable memory. Full inference on a T4
with these settings still needs to be confirmed; neither runtime nor total
memory is guaranteed. The settings are saved in `run_manifest.json` and printed
in `inference.log`.

## Progress and process handling

AF3 compiles each prediction into one GPU program, so it normally prints nothing
during inference. The runner wraps AF3's trunk recycle loop and diffusion loop
(without editing AF3 files) so that each finished iteration reports to the log:

```text
AF3 progress: trunk pass 3/11 at 07:31:05 (2m 01s per pass, about 16m 08s left)
AF3 progress: diffusion step 100/200 at 07:58:40 (0m 41s per 20 steps, about 3m 25s left)
```

There is one line per trunk pass (the initial pass plus each recycle) and one
line per 10% of diffusion steps. The estimate averages the completed intervals
of the current phase and excludes compilation and the confidence head. Results
are unchanged; each report reads back one number so that it runs after that
iteration. Boltz shows its own progress bar.

If the prediction cell is interrupted or fails, the AF3 or Boltz process is
stopped so that it does not keep running in the background and holding GPU
memory. Boltz reports unreadable inputs ("Failed to process") and GPU
out-of-memory errors ("ran out of memory, skipping batch") while exiting
normally; the pipeline treats those lines as errors and shows Boltz's message.

## Molecule selection

Cases are drafted automatically for **any GPCR** (`gpcr_pipeline/drafting.py`):

- **Receptor:** the one protein chain whose UniProt accession (from the file's own
  UniProt mapping) is annotated in UniProt as a G-protein coupled receptor (keyword
  KW-0297). UniProt is queried once per accession and cached in `<cache>/uniprot.json`.
- **G protein:** chains whose UniProt gene is a G-protein subunit (GNA\*, GNB\*,
  GNG\*) or whose deposited name contains "guanine nucleotide-binding protein"
  (this includes engineered mini-G proteins). They form one PRODIGY partner.
- **Ligands:** all non-water small molecules except common additives (sterols such as
  cholesterol, lipids, detergents, glycans, ions, buffer and crystallization molecules;
  see `ADDITIVES`). Nucleotides (GDP, GTP, analogs) are kept as cofactors: present in
  the prediction input but not scored. Some genuine ligands of lipid-sensing receptors
  are on the additive list (e.g. palmitate `PLM`); `--keep-ligand PLM` (or
  `keep_ccd=["PLM"]` in the notebook) counts them as ligands.
- **Other proteins** (antibodies such as scFv16, nanobodies, Fabs, separate BRIL
  chains, arrestins) are left out of the prediction; `--include-auxiliary` keeps them
  as auxiliary chains. They are not part of any reported value either way. They can
  still shape the G protein in the experimental structure, so the prediction is made
  without a molecule that was present in the reference. Without scFv16, 8J19 drops
  from about 1,460 to about 1,190 tokens.
- **Skipped files:** a file with no GPCR chain, or with two or more receptor chains
  (dimers and larger receptor complexes), or a receptor chain mapping to several
  GPCRs (chimeras), is skipped and listed with the reason; the other files continue.

`prepare` (and the notebook's case cell) prints the drafted cases and skipped files
before any prediction. `--cases-json` (or explicit `CaseSpec` objects) replaces the
automatic draft. Waters are excluded. This version supports proteins and small
molecules, not nucleic-acid or branched-polymer inputs.

## MSA and templates

**Templates are off by default** (`max_templates=0`). Neither AF3 nor Boltz
receives structural templates, so predictions rely on sequence, MSAs, and the
learned model only, approximating prediction without known related structures.
No template search or receptor exclusion lookup runs, AF3 receives an explicit
empty template list for every protein chain, and `run_manifest.json` records
`"templates": "disabled (max_templates=0)"`. Setting `max_templates` to a positive
number enables the template search described below.

This is not a fully de novo setting: both models were trained on PDB structures
(AF3 up to 2021-09-30, Boltz-2 up to 2023-06-01; Boltz-1's cutoff was not verified here) and can still recognize related
receptors and G proteins through the MSA and their learned weights. All GPR84
entries used during development were released later (from 2023-06-21 on), so
none of them was in either training set.

- The class AF3 fork queries the ColabFold/MMseqs2 server for unpaired and paired
  protein MSAs. The run stops if a protein has no unpaired MSA hits; it does not
  silently switch to a single sequence. MSA depths are saved.
- With templates enabled, the pipeline searches experimental PDB protein entities through RCSB sequence
  search. It selects up to four templates per protein from different entries,
  with at least 30% resolved query coverage. Search results use an identity cutoff
  of 0.3 and an E-value cutoff of 0.001. Global BLOSUM62 alignments map the full
  query and template sequences, including unresolved residues.
- Every PDB entry containing the same receptor is excluded from template search,
  even when searching for G-protein or antibody templates. The pipeline looks up
  experimental entries by the receptor's UniProt accession and refreshes that
  lookup for each run. The GPR84 draft uses `Q9NQS5`. For other receptors the
  accession comes from the deposited metadata, or from `CaseSpec.receptor_accessions`.
  Missing or ambiguous receptor identity stops the run. Add other IDs to `excluded_template_ids` or set `max_template_date`
  to impose a release cutoff. Cached search results include these settings in
  their cache key. A chain with no usable template stops the run.
- Templates contain one protein chain, not ligand coordinates or the original
  receptor/G-protein arrangement. The AF3 input contains sequences and ligand CCD
  codes. It does not contain the selected experimental coordinates.
- AF3's own structure parser reads candidate files. Its chain filter extracts the
  matching protein entity, retaining unresolved residues, and its mmCIF writer
  retains the release date. There is no custom template writer.
- Every serialized template is read again by AF3 and passed through AF3's
  `get_polymer_features` before MSA generation or GPU inference. This checks the
  actual template feature conversion, including residue mapping and atom coordinates.
- Excluding templates does not remove structures from the predictor's training data.

Input sequences retain the deposited construct, including tags, mutations, and
unresolved residues. CCD codes specify small-molecule chemistry. Unavailable CCD
components or unsupported chemistry cause an error rather than molecule removal.

## Boltz

Boltz (package 2.2.1) predicts the same case as AF3. `boltz_model` selects the
model: `"boltz1"` (default, `--model boltz1`) or `"boltz2"` (`--model boltz2`).
The predictor and its dataset rows and folders are named `Boltz-1` or `Boltz-2`.
Boltz-1 was chosen after Boltz-2 ran out of GPU memory on 8J19 on a 24 GB L4.
Boltz-1 runs in full precision (fp32) in this package and does not accept
templates; with templates enabled it stops with Boltz's error.

The pipeline translates the AF3 input into a Boltz input with the same chain IDs,
sequences, modified residues, ligand CCD codes, and templates.

- **Templates:** none by default, as for AF3. With templates enabled, Boltz-2 receives only the highest-ranked template of each chain
  (`boltz_templates_per_chain=1`), taken from AF3's template list; AF3 receives up
  to `max_templates` (4) per chain. Boltz-2 treats every template file as a
  separate complex-wide template and processes all of them at once, with
  full-precision features the size of the whole complex for each. With 4
  templates for each of 5 chains (20 files), 8J19 ran out of memory on a 24 GB L4
  in the first second. AF3 instead combines one template per chain into each of
  its 4 template slots. Merging per-chain templates from different PDB entries
  into one Boltz template file is not an option, because Boltz lets chains in the
  same file see each other's relative positions. Boltz realigns each template to
  its query chain with an ungapped local alignment, so its residue mapping can
  differ from AF3's global BLOSUM62 mapping. **This is a difference between the
  predictors' inputs and should be stated when comparing them.**
- **MSAs:** Boltz queries the ColabFold server itself (`--use_msa_server`, greedy
  pairing). Its alignments can therefore differ from AF3's. With several seeds,
  later seeds reuse the MSA files from the first seed's run.
- **MSA depth:** AF3 keeps up to 16,384 MSA rows and, on every trunk pass,
  randomly samples 1,024 of them for its MSA module (`num_msa`). Boltz-2 by
  default uses all loaded rows (up to 8,192) on every pass, which ran out of GPU
  memory for 8J19 on a 24 GB L4. The pipeline therefore passes
  `--subsample_msa --num_subsampled_msa 1024` (`boltz_msa_rows=1024`): Boltz
  samples a new random 1,024 rows on every recycle, as AF3 does. This departs
  from Boltz's default and is recorded in `run_manifest.json`.
- **Sampling:** both predictors use the same seeds, `num_recycles` (Boltz
  `--recycling_steps`), `num_diffusion_samples`, and 200 diffusion steps. Boltz
  uses its default step scale for Boltz-2 (1.5) and no steering potentials.
  Boltz runs one process per seed.
- **GPU kernels and chunking:** cuEquivariance kernels are used only on GPUs with
  optimized versions (compute capability 8.0, e.g. A100, or 9.0+, e.g. H100). On
  other GPUs (T4, L4) they fall back to a generic kernel, and using kernels also
  turns off Boltz's own chunking of triangle attention; 8J19 then ran out of memory
  on a 24 GB L4. There the pipeline passes `--no_kernels`, so Boltz computes
  triangle attention in row chunks (128 rows for inputs above 384 tokens). The
  input and results are the same; peak memory is lower and prediction is slower.

## Prediction selection

Each predictor generates the requested samples for each seed. The pipeline picks
the sample with the highest model confidence: AF3 `ranking_score` or Boltz
`confidence_score`. Ties use the lowest seed and then sample ID. The experimental
RMSD is **not** used to choose a sample. The selected structure and its confidence
summary are copied to `<predictor>/selected/`; original outputs are retained for audit.

## Dataset

Each completed case has an **Experiment** row and one row per predictor (**AF3**,
**Boltz-1** or **Boltz-2**). `structure_id` links the rows to the input and result files.
`dataset.json` uses JSON `null` for not-applicable values; `dataset.csv` uses
empty fields.

| Column | Meaning |
| --- | --- |
| `structure_id` | Unique case identifier shared by the case's rows. |
| `receptor` | Receptor name or deposited entity description. |
| `ligand` | Selected ligand CCD codes, separated by `;`, or null. |
| `g_protein` | Selected G-protein subunit descriptions, or null. |
| `predictor` | `Experiment`, `AF3`, `Boltz-1`, or `Boltz-2`. |
| `other_components` | List of names of components in the experimental structure not listed as receptor, study ligand, or G protein. Includes auxiliary proteins, other small molecules, and water when present. Empty list if none. |
| `experimental_structure_url` | RCSB PDB link to the experimental entry used as the reference. |
| `rmsd_total` | Optimal global RMSD of receptor/G-protein backbone atoms plus selected ligand heavy atoms. |
| `rmsd_ligands_receptor_aligned` | Ligand heavy-atom RMSD after receptor alignment, with no ligand refit. |
| `rmsd_proteins_receptor_aligned` | G-protein backbone RMSD after receptor alignment, with no G-protein refit. |
| `rmsd_receptor` | Optimal receptor backbone RMSD over natural receptor residues (no tags, fusions, or mutated positions). |
| `rmsd_interface_receptor_aligned` | Receptor backbone RMSD at the receptor batch's G-protein interface residues, after a fit on all natural receptor residues. Measures interface shape and placement relative to the receptor. |
| `rmsd_interface_interface_aligned` | Receptor backbone RMSD at the same interface residues, after a fit on those residues only. Measures local interface shape. |
| `binding_energy_experimental` | PRODIGY estimate from the experimental receptor/G-protein complex. Repeated in all rows of the case. |
| `binding_energy_predicted` | PRODIGY estimate from the predicted complex. Null in the Experiment row. |

All RMSDs are in **angstroms**. All experimental-row RMSDs are set to **0**,
including absent components, as specified for this dataset. Predictor-row ligand
or G-protein RMSDs are null when that component is absent. Both energy columns are
null when the case has no G protein.

The two reference-description fields are the same in all rows of a case.
`other_components` describes the experimental file, including components omitted
from prediction. Names are taken from the deposited metadata, with CCD codes used
when a small-molecule name is unavailable. Repeated names appear once. JSON stores
this field as a list; CSV stores the list as JSON text within one cell.

### Atom matching

Protein RMSDs use **N, CA, C, O** backbone atoms. They use the same full-sequence
positions in both structures, not author residue numbers or an alignment of
coordinates. Unresolved experimental atoms have no comparison coordinate and
are omitted. A missing predicted counterpart is an error. The chosen alternate
conformer is the residue conformer with the largest summed occupancy; shared
atoms are retained. Hydrogens, deuterium, zero-occupancy atoms, and the C-terminal
OXT oxygen (written or omitted by file convention) are excluded.

Ligands match by the assigned chain and CCD atom name. These are atom-name RMSDs;
chemically equivalent atom permutations are not minimized. Ligand placement is
measured in the receptor frame, so independently fitting the ligand cannot hide
a displaced pose. Multiple ligands or G-protein chains contribute one pooled,
atom-weighted RMSD. Atom counts and the receptor transform are saved.

### Receptor batches and the G-protein interface

All cases whose receptor has the same UniProt accession form a **receptor batch**
(for example, every GPR84 structure in a run). The G-protein interface is a
property of the receptor, so it is defined once per batch from the experimental
structures, before any prediction, and then scored in every case of the batch,
including inactive or G-protein-free cases.

1. **UniProt numbering.** Each receptor chain is mapped to UniProt positions with
   the deposited sequence alignment (`_struct_ref_seq`). Only **natural receptor
   residues** are used: tags, linkers, and fusion proteins (such as BRIL or LgBiT)
   have no receptor UniProt position, and positions listed as differing from
   UniProt (`_struct_ref_seq_dif`, e.g. engineered mutations) are removed. A
   receptor chain without this mapping stops the run; use deposited mmCIF files.
2. **Contacts.** In each G-protein-bound experimental structure of the batch, a
   natural receptor residue is in contact if any of its heavy atoms is within
   `interface_cutoff` (10 Å) of any heavy atom of the selected G-protein chains.
   Each distinct structure and chain selection counts once.
3. **Consensus.** The interface is the set of residues in contact in at least
   `interface_consensus` (80%) of the batch's G-protein-bound structures. A residue
   unresolved in a structure does not count as a contact there.
4. **Scoring.** Both interface columns use receptor backbone atoms (N, CA, C, O) of
   the interface residues. Interface atoms without a coordinate in the case
   (outside the construct, replaced by a fusion, mutated, or unresolved) are
   **assumed to align perfectly**: they add zero deviation but remain in the
   denominator. This lowers the RMSD when many interface atoms are missing, so
   `rmsd_audit.json` reports the compared and assumed-aligned atom counts.
   The receptor-aligned column fits on natural receptor residues only, so fusion
   proteins and tags do not influence the frame.

The definition is saved in `receptor_interfaces/<accession>.json` with the
per-residue contact fractions, contributing structures, and a SHA-256 hash that
is also recorded in each case's `rmsd_audit.json` and in `run_manifest.json`.
A batch without any G-protein-bound structure has no interface; its interface
columns are null. The interface depends on which structures are in the run:
adding or removing a G-protein-bound structure can change it.

With the 11 GPR84 entries used during development (9 G-protein-bound), the
interface is 79 residues at the cytoplasmic ends of TM1/ICL1, TM3/ICL2, TM5, TM6,
and helix 8.

**Assumption about construct modifications.** Experimental constructs differ from
the native receptor: thermostabilizing mutations, truncations, tags, and fusion
proteins. The interface columns score only natural receptor residues and assume
that the remaining modifications do not change the conformation of those
residues. This is reasonable for distant tags and for fusions in regions that are
disordered anyway (in GPR84, ICL3 residues 221-308 are unresolved even in
structures without a fusion), but it is an assumption. Fusions inside the
cytoplasmic loops sit next to the G-protein interface and can bias the positions
of TM5 and TM6. One check is to compare experimental structures of the same state
that use different constructs.

The same natural-residue rule applies to every use of the receptor: `rmsd_receptor`,
the receptor fit that frames `rmsd_ligands_receptor_aligned` and
`rmsd_proteins_receptor_aligned`, the receptor atoms in `rmsd_total`, and the
receptor atoms in the PRODIGY inputs. Fusion proteins and tags in the receptor
chain therefore never enter a reported value.

### PRODIGY

PRODIGY 2.5.1 computes a binding-energy **estimate**, not a measured affinity.
Both inputs contain the same experimentally resolved receptor/G-protein heavy
atoms. The experimental input is therefore the same for every predictor and is
scored once per case. Ligands, cofactors, auxiliary proteins, and waters are omitted from this
protein-protein estimator. A receptor/G-protein energy therefore depends on their
structure, not directly on the presence of the ligand. PRODIGY requires standard
amino acids and a protein interface; unsupported residues or no contacts stop
the calculation instead of producing a false zero or an invented affinity.

## Output files

Each run saves `dataset.csv`, `dataset.json`, and `run_manifest.json`.
Each case saves the experimental input, chain mappings, template IDs and source
hashes. Each predictor folder (`AF3/`, `Boltz-1/` or `Boltz-2/`) saves its prepared inputs and
MSAs, logs, selected prediction, RMSD atom counts (`rmsd_audit.json`), PRODIGY
input PDB files, and PRODIGY results (`prodigy/`). A failed case writes `error.json` and
raises the error. Completed cases remain saved. Existing runs are not overwritten;
use a new output directory for another run.

## Local analysis tests

```text
python -m pip install -e ".[test]"
python -m pytest -q
```

The analysis tests use small synthetic structures, known coordinate transforms,
and test-only predictor/affinity doubles. Template integration tests use the real
AF3 parser and feature code when AF3 is installed; otherwise those tests are
explicitly skipped. Tests do not download model weights or run neural-network
inference. Full inference and real PRODIGY execution require the Colab environment.
`scripts/build_notebook.py` regenerates the notebook with visible Markdown titles.

## Sources

- [AF3 input format and templates](https://github.com/google-deepmind/alphafold3/blob/main/docs/input.md)
- [Class AF3 fork, pinned runner](https://github.com/sokrypton/alphafold3/blob/v3.1.5/run_alphafold.py)
- [Boltz repository and prediction input format](https://github.com/jwohlwend/boltz/blob/main/docs/prediction.md)
- [Boltz-1 technical report](https://doi.org/10.1101/2024.11.19.624167)
- [Boltz-2 technical report](https://doi.org/10.1101/2025.06.14.659707)
- [RCSB sequence search](https://search.rcsb.org/)
- [PRODIGY implementation](https://github.com/haddocking/prodigy)
- [PRODIGY manual](https://wenmr.science.uu.nl/prodigy/manual)
- [Official AF3 model parameter terms](https://github.com/google-deepmind/alphafold3/blob/main/WEIGHTS_TERMS_OF_USE.md)
