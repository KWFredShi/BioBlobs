[![arXiv](https://img.shields.io/badge/arXiv-2510.01632-b31b1b.svg)](https://arxiv.org/abs/2510.01632)
---

# BioBlobs: Differentiable Graph Partitioning for Protein Representation Learning

## Framework Overview

```
+-----------------------------+
|      Protein Structure      |
|  nodes: residues / atoms    |
|  edges: spatial contacts    |
+-----------------------------+
              |
              v
+-----------------------------+
|          Encoder            |
|  GVP / GearNet / ESM2       |
+-----------------------------+
              |  node features  N x D
              |
      +-------+-------+
      |               |
  (baseline)      (BioBlobs)
      |               |
      v               v
+----------+   +------------------+
|  Pooling |   |   Partitioner    |
| mean/max |   | BioBlobs /       |
|          |   | DiffPool/Louvain |
+----------+   +------------------+
      |               |  blobs  K x D
      |               v
      |        +------------------+
      |        |   VQ Codebook    |  (optional)
      |        +------------------+
      |               |
      v               v
+----------+   +------------------+
|   MLP    |   |   MIL Decoder    |
|  Decoder |   | attention pooling|
+----------+   +--------+---------+
      |                 |
      |          +------+------+
      |          |             |
      |     (logits)    (attention weights)
      |          |             |
      +----+-----+             v
           |             +------------------+
           v             | Interpretability |
   +--------------+      | blob ranking     |
   | Logits  B x C|      | mapped to struct |
   +--------------+      +------------------+
```

## Installation

Create and activate a local uv virtual environment in this codebase:
```bash
uv venv .venv --python 3.12
source .venv/bin/activate
```

Install dependencies:
```bash
# PyTorch with CUDA 12.8
uv pip install torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 --index-url https://download.pytorch.org/whl/cu128

# PyTorch Geometric
uv pip install torch_geometric
uv pip install pyg_lib torch_scatter torch_sparse torch_cluster torch_spline_conv -f https://data.pyg.org/whl/torch-2.7.0+cu128.html

# Other dependencies
uv pip install -r requirements.txt
```

## Usage

### Baseline Training (Encoder + Decoder Only)

To run the baseline setting (encoder + decoder only), use `conf/baseline_example.yaml`. This will download and preprocessed enzyme commission dataset in `./data/ec_proteinshake`. 

First baseline run for testing and downloading dataset:

```bash
python run_bioblobs_lightning.py
```

Baseline run with explicit overrides:

```bash
python run_bioblobs_lightning.py \
  training.epochs=100 \
  training.batch_size=128 \
  training.num_workers=8 \
  wandb.job_name=lightning_baseline
```

Notes:
- `baseline_example.yaml` sets `partitioners=none`, `codebooks=none`, `encoders=gvp`, `decoders=mlp`, and `pooling=mean`.
- `baseline_example.yaml` also overrides dataset defaults to `datasets.test_mode=false` and `datasets.edge_types=eps_8`.
- Enable W&B explicitly with `wandb.use_wandb=true` (default is `false`).
- The runner now saves `resolved_config.yaml`, `metrics_summary.json`, and tests from the best validation checkpoint rather than the last epoch weights.
- Single runs now write into the structured `outputs/baselines/...` tree.
- Supported ProteinShake task combos:
  - EC / Pfam: `tasks=multi-class`
  - GO: `datasets=go tasks=multi-label datasets.go_branch=<molecular_function|biological_process|cellular_component>`
- Primary validation metric is task-specific:
  - EC / Pfam: `val_acc`
  - GO: `val_fmax`

### Baseline Sweep + Fixed-Seed Eval

Run the preset W&B sweep for `gvp` on EC random split:

```bash
wandb sweep conf/sweeps/baseline_gvp_ec_random.yaml
wandb agent <ENTITY/PROJECT/SWEEP_ID>
```

The preset tunes:

- `training.lr`
- `training.batch_size`
- `training.weight_decay`
- `training.warmup_epochs`
- `encoders.drop_rate`
- `decoders.drop_rate`
- `encoders.num_layers`

Then run the best config with up to 3 fixed seeds:

```bash
python run_baseline_seed_runs.py \
  --sweep-id <ENTITY/PROJECT/SWEEP_ID> \
  --num-runs 3
```

Fixed-seed mapping:

- `--num-runs 1` -> seed `0`
- `--num-runs 2` -> seeds `0,1`
- `--num-runs 3` -> seeds `0,1,2`

The seed-eval command now writes promoted configs and summaries under the structured experiment tree in `outputs/baselines/...` or `outputs/mil/...`, depending on the active config.

For the full EC baseline matrix, including `structure`, `gearnet`, `gearnet_edge`, `esm2_static`, and the ESM2 cache warmup workflow, use [baselines_exp.md](baselines_exp.md).
For the current non-EC ProteinShake rollout on `pfam` and GO, use [docs/proteinshake_experiment_workflows.md](docs/proteinshake_experiment_workflows.md).

### Partitioner + Multiple Instance Learning Training

Use the MIL configuration to train/test on EC with:

```bash
python run_bioblobs_mil.py
```

This uses `conf/config_mil.yaml`, which enables:
- `encoders=gvp`
- `partitioners=diffpool`
- `decoders=mil`
- `codebooks=none`

By default, dataset config may run in test mode depending on `conf/datasets/ec.yaml`.
For a full EC run:

```bash
python run_bioblobs_mil.py \
  datasets.test_mode=false \
  training.epochs=100 \
  training.batch_size=128 \
  training.num_workers=8 \
  wandb.job_name=mil_ec_full
```

Notes:
- The script runs both training and test (`fit` then `test`) in one command.
- The MIL entrypoint uses the same shared runner as the baseline entrypoint, including task-aware checkpoint monitoring and metric summaries.
- MIL decoder returns attention weights (`return_attention=true`) for blob-level interpretability.
- Enable W&B with `wandb.use_wandb=true`.
- Single runs now write into the structured `outputs/mil/...` tree.

### BioBlobs Partitioner Experiments

To run the new proposal-style BioBlobs partitioner, override `partitioners=bioblobs`
on the MIL entrypoint:

```bash
python run_bioblobs_mil.py \
  partitioners=bioblobs \
  datasets.test_mode=false \
  training.epochs=100 \
  training.batch_size=128 \
  training.num_workers=8 \
  wandb.job_name=bioblobs_gvp_ec
```

Useful BioBlobs partitioner overrides:

```bash
python run_bioblobs_mil.py \
  partitioners=bioblobs \
  partitioners.max_clusters=8 \
  partitioners.locality_radius=12.0 \
  partitioners.distance_bias_weight=0.5 \
  partitioners.membership_l1_weight=1e-4 \
  partitioners.presence_l1_weight=1e-4 \
  partitioners.presence_threshold=0.5
```

Switch encoders the same way you do for baseline runs. Examples:

```bash
# GearNet + BioBlobs
python run_bioblobs_mil.py \
  partitioners=bioblobs \
  encoders=gearnet \
  datasets.test_mode=false \
  wandb.job_name=bioblobs_gearnet_ec

# GearNet-Edge + BioBlobs
python run_bioblobs_mil.py \
  partitioners=bioblobs \
  encoders=gearnet_edge \
  datasets.test_mode=false \
  wandb.job_name=bioblobs_gearnet_edge_ec

# Static ESM2 residue embeddings + BioBlobs
python run_bioblobs_mil.py \
  partitioners=bioblobs \
  encoders=esm2_static \
  datasets.test_mode=false \
  wandb.job_name=bioblobs_esm2_ec
```

Notes:
- `partitioners=bioblobs` uses the config in `conf/partitioners/bioblobs.yaml`.
- The BioBlobs partitioner is MIL-first: it emits a fixed blob proposal budget and
  the MIL decoder decides which blobs matter.
- The partitioner exposes `cluster_presence`, `seed_indices`, and soft
  residue-to-blob assignments for interpretability export.
- For post-hoc exports, inactive blobs are filtered by `presence_threshold`, then
  residues are assigned with `attention_weight * membership`.

### Encoder Compatibility for BioBlobs Partitioner

The current BioBlobs partitioner is encoder-agnostic across the encoders already
supported in this repo: `gvp`, `gearnet`, `gearnet_edge`, and `esm2_static`.

The compatibility contract is:
- the encoder must leave `batch_data.node_features` for the partitioner
- the featurizer / batch object must preserve CA coordinates in `batch_data.x`
- `batch_data.batch` must be present
- `batch_data.mask` is optional and will be used when available

So it is not encoder-agnostic in the fully abstract sense of "works with any
encoder automatically". It is agnostic to encoder internals, but it is still
coordinate-dependent because locality is computed from `batch_data.x`.

### Blob Robustness Analysis & Browser

Run robustness analysis to compare blob assignments across seeds and export per-protein 3D viewers:

```bash
# Run robustness for one encoder (exports + metrics)
python bioblobs/analysis/run_blob_robustness.py \
  --seed-eval-dir outputs/mil/ec_l3/random/esm2_static/bioblobs/seed_eval/best_of_<SWEEP_ID> \
  --split val \
  --output-dir outputs/analysis/robustness/ec_l3_random_esm2_static_bioblobs

# Run all encoders for EC Level 3
bash analysis/run_robustness_ec_l3.sh
```

Browse per-protein blob visualizations (interactive 3Dmol.js viewer):

```bash
python -m http.server 8000 \
  --directory outputs/analysis/robustness/ec_l3_random_esm2_static_bioblobs/exports/seed_0/browser
# Open http://localhost:8000
```

Plot summary figures across encoders:

```bash
python analysis/figures/plot_robustness.py --ec-level 3 --split random
# Or all combinations:
bash analysis/plot_all_robustness.sh
```

### M-CSA Catalytic Site Browser

The M-CSA browser fetches all entries from the [Mechanism and Catalytic Site Atlas](https://www.ebi.ac.uk/thornton-srv/m-csa/), downloads the corresponding PDB structures from RCSB, and builds a static HTML viewer where you can browse enzyme entries, inspect 3D structures, and explore manually curated catalytic residues highlighted in the viewer.

**Build the browser (test run — 20 entries):**

```bash
python run_mcsa_browser.py \
  --output-dir outputs/mcsa_browser \
  --cache outputs/mcsa_browser/mcsa_cache.json \
  --max-entries 20
```

**Build the full browser (~998 entries, takes a few minutes for PDB downloads):**

```bash
python run_mcsa_browser.py \
  --output-dir outputs/mcsa_browser \
  --cache outputs/mcsa_browser/mcsa_cache.json
```

**Serve and open:**

```bash
python -m http.server 8000 --directory outputs/mcsa_browser/browser
# Then open http://localhost:8000
```

**CLI arguments:**

| Argument | Default | Description |
|---|---|---|
| `--output-dir` | *(required)* | Output directory; browser files go into `<output-dir>/browser/` |
| `--cache` | `None` | Path to cache downloaded M-CSA JSON (skips API fetch on re-runs); keep it inside `--output-dir` or omit to skip caching |
| `--max-entries` | `None` | Limit entries processed (useful for quick tests) |

Notes:
- PDB files are downloaded into `<output-dir>/browser/assets/pdb/` and served alongside the HTML — no internet required once built.
- The `--cache` file stores the parsed M-CSA entry+residue data. On re-runs it is loaded immediately, making rebuilds (e.g. after HTML changes) near-instant.
- The viewer shows the full protein structure by default, with catalytic residues highlighted in yellow.

## Development

### Add New Encoders

To add encoder backbones (for example, `GearNet`) and validate them quickly with baseline settings, follow:

- [TODO/Add_New_Encoders.md](TODO/Add_New_Encoders.md)

This guide covers:
- Required files to implement (`conf/encoders`, encoder module, dataset featurization in `bioblobs/datasets/featurizers.py`)
- How to wire encoder config so dataset featurization follows automatically from `cfg.encoders`
- Smoke-test and baseline validation commands

### Add New Partitioners

To add partitioners (for example, soft clustering with DiffPool-style assignment), follow:

- [TODO/Add_New_Partitioner.md](TODO/Add_New_Partitioner.md)

This guide covers:
- Required files for a new partitioner module + config
- Interface contract (`cluster_features`, `cluster_batch`)
- Soft clustering example and optional partitioner-specific losses
- Smoke-test and MIL/baseline validation commands

### Add New Classification Tasks

To add new protein-wise classification tasks while reusing the current `ec_proteinshake` format, follow:

- [TODO/ADD_New_Classification_Task.md](TODO/ADD_New_Classification_Task.md)

This guide covers:
- Required dataset layout (`pdb/`, split CSVs, `labels.csv`, `token_maps.json`)
- Label/token-map conventions with `ec_level`
- Baseline and MIL training commands
- Cache hygiene and validation checks
