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
| mean/max |   | Louvain/DiffPool |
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
python run_bioblobs_lightning.py --config-name baseline_example
```

Baseline run with explicit overrides:

```bash
python run_bioblobs_lightning.py \
  --config-name baseline_example \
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

The seed-eval command exports the selected best config to `outputs/best_configs/...` and writes aggregate summaries to `outputs/seed_runs/...` with test `mean +- std`.

For the full EC baseline matrix, including `structure`, `gearnet`, `gearnet_edge`, `esm2_static`, and the ESM2 cache warmup workflow, use [baselines_exp.md](baselines_exp.md).

### Partitioner + Multiple Instance Learning Training 

Use the MIL configuration to train/test on EC with:

```bash
python run_bioblobs_mil.py
```

This uses `conf/config_mil.yaml`, which enables:
- `encoders=gvp`
- `partitioners=louvain`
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
- Louvain partitions are loaded/generated automatically and cached under `datasets.data_dir/louvain_partition_cache`.
- MIL decoder returns attention weights (`return_attention=true`) for blob-level interpretability.
- Enable W&B with `wandb.use_wandb=true`.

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
