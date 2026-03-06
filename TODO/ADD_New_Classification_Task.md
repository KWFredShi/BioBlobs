# Add New Protein-Wise Classification Tasks (Using `ec_proteinshake` Format)

This guide shows how to add more **single-label protein-wise classification tasks** without changing the data ingestion stack.  
Assumption: you will prepare your task data in the existing layout under `./data/ec_proteinshake`.

Scope:
- Binary or multi-class classification (`y` is one class index per protein)
- Reuse current training scripts (`run_bioblobs_lightning.py`, `run_bioblobs_mil.py`)
- Reuse current dataset loader (`get_dataset` for `dataset_name: ec`)

Out of scope:
- Multi-label classification (requires training/loss changes)

## 1) Required On-Disk Format

The loader expects this structure:

```text
data/ec_proteinshake/
├── pdb/
│   ├── <pdb_id_1>.pdb
│   ├── <pdb_id_2>.pdb
│   └── ...
├── random/                       # or structure/
│   ├── train_split.csv
│   ├── val_split.csv
│   └── test_split.csv
├── labels.csv
└── token_maps.json
```

### `train_split.csv`, `val_split.csv`, `test_split.csv`

Each file must contain a `pdb_id` column:

```csv
pdb_id
1abc
2def
...
```

### `labels.csv`

Must contain columns `pdb_id,label`:

```csv
pdb_id,label
1abc,kinase
2def,phosphatase
...
```

Important:
- `pdb_id` must match PDB filenames (without `.pdb`).
- `pdb_id` values should align with split CSVs.

### `token_maps.json`

Maps label tokens to integer class IDs by level.  
The loader uses `token_maps[str(ec_level)]`.

For most new tasks (flat labels), use level 1 only:

```json
{
  "1": {
    "kinase": 0,
    "phosphatase": 1,
    "transferase": 2
  }
}
```

## 2) Labeling Rules (How `ec_level` Is Used)

Current loader logic:
- reads `labels.csv -> label` as string
- splits label by `.` into parts
- selects `parts[ec_level - 1]`
- maps token with `token_maps[str(ec_level)]`
- writes integer class to `structure["label"]`

Practical recommendation for new tasks:
- use `ec_level=1`
- store flat class names in `labels.csv` (no dot hierarchy needed)
- provide `token_maps.json` with key `"1"`

If you intentionally use hierarchical labels, keep dot-separated strings and provide matching token maps for each level you plan to train on.

## 3) Config Setup

You can either:
1. Reuse `conf/datasets/ec.yaml` with CLI overrides, or
2. Create a dedicated dataset config (recommended), e.g. `conf/datasets/my_task.yaml`.

Minimal config pattern:

```yaml
dataset_name: ec                  # keep this as 'ec' to use current loader
split: random                     # must match folder name under ec_proteinshake/
split_similarity_threshold: 0.7
data_dir: /abs/path/to/data
test_mode: false
edge_types: eps_8
ec_level: 1                       # select token_maps["1"]
preprocessing:
  min_backbone_completion: 0.95
  num_workers: 8
device: cpu
```

Notes:
- `dataset_name` should remain `ec` unless you also modify `get_dataset`.
- `split` must match an existing subfolder (`random` or `structure`).
- Encoder selection now lives under `cfg.encoders`, not the dataset config.

## 4) Training Commands

### Baseline (encoder + MLP decoder)

```bash
python run_bioblobs_lightning.py \
  --config-name baseline_example \
  datasets.data_dir=/home/wangx86/ongoing/BioBlobs/data \
  datasets.split=random \
  datasets.ec_level=1 \
  datasets.test_mode=false \
  wandb.job_name=my_task_baseline
```

### MIL (encoder + partitioner + MIL decoder)

```bash
python run_bioblobs_mil.py \
  datasets.data_dir=/home/wangx86/ongoing/BioBlobs/data \
  datasets.split=random \
  datasets.ec_level=1 \
  datasets.test_mode=false \
  wandb.job_name=my_task_mil
```

Both scripts train and then run test evaluation in one command.

## 5) Cache Hygiene (Very Important)

If you change labels, splits, or protein membership, clear stale caches before rerunning:

```bash
rm -rf data/ec_proteinshake/cache
rm -rf data/louvain_partition_cache
```

Why:
- `ec_proteinshake/cache/*.pt` caches parsed structures + old labels
- `louvain_partition_cache/*.pt` caches partitions keyed by config, not by actual split file content

Keeping stale caches can silently train on wrong labels/splits.

## 6) Quick Validation Checklist

Before long training runs:
1. Verify all split `pdb_id`s exist in `labels.csv`.
2. Verify all split `pdb_id`s have corresponding PDB files.
3. Verify each label token exists in `token_maps[str(ec_level)]`.
4. Run a short smoke test:

```bash
python run_bioblobs_lightning.py \
  --config-name baseline_example \
  datasets.test_mode=true \
  training.epochs=1 \
  training.batch_size=8 \
  training.num_workers=0 \
  wandb.use_wandb=false
```

Expected:
- dataset loads without token-map errors
- `Num classes` matches your `token_maps` size
- training/validation/test complete successfully

## 7) Common Failure Modes

1. `KeyError` during label mapping:
- token missing in `token_maps[str(ec_level)]`

2. Wrong class IDs due to stale cache:
- clear `data/ec_proteinshake/cache` and rerun

3. Split mismatch:
- split CSV references `pdb_id` not found in `labels.csv` or `pdb/`

4. Unexpected fallback to class 0:
- label string has fewer levels than `ec_level`
- keep `ec_level=1` for flat tasks

## 8) Optional Next Step (Cleaner Naming)

If you want a cleaner task name than `ec`, you can add a new dataset branch in `bioblobs/datasets/proteinshake_dataset.py::get_dataset`.  
This is optional. For fast iteration, reusing `dataset_name: ec` with the current `ec_proteinshake` format is the lowest-friction path.
