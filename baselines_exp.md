# Baseline experiments on `proteinshake_ec` (EC level 1)

Scope: encoder + mean pooling + MLP decoder only. No sweep / hyperparameter search.

## What is runnable today

- Dataset path in this repo: `data/ec_proteinshake/`
- Task setting: `datasets.dataset_name=ec` (always EC level 1)
- Available local splits: `random`, `structure`
- Current class count at EC level 1: `7`

Split sizes already present in `data/ec_proteinshake/`:

- `random`: train `14042`, val `780`, test `781`
- `structure`: train `11488`, val `1496`, test `1560`

## Important config rules

- Use `run_bioblobs_lightning.py --config-name baseline_example`
- Encoder selection is defined only by `encoders=<name>` / `cfg.encoders.name`
- `training.num_workers` only controls the PyG dataloaders
- PDB parsing / preprocessing workers are controlled separately by `datasets.preprocessing.num_workers`
- If you change `datasets.edge_types`, clear `data/ec_proteinshake/cache/` before rerunning

## Smoke test

Use this first to confirm the baseline entrypoint works on your machine:

```bash
.venv/bin/python run_bioblobs_lightning.py --config-name baseline_example \
  datasets.test_mode=true \
  datasets.preprocessing.num_workers=1 \
  training.epochs=1 \
  training.batch_size=2 \
  training.num_workers=0 \
  wandb.use_wandb=false
```

## Full baseline runs

For `gvp`, `gearnet`, and `gearnet_edge`:

```bash
for split in random structure; do
  for encoder in gvp gearnet gearnet_edge; do
    .venv/bin/python run_bioblobs_lightning.py --config-name baseline_example \
      encoders=$encoder \
      datasets.split=$split \
      datasets.test_mode=false \
      datasets.preprocessing.num_workers=8 \
      training.epochs=100 \
      training.batch_size=128 \
      training.num_workers=8 \
      wandb.job_name=ec_level1_${split}_${encoder}
  done
done
```

For `esm2_static`:

```bash
# First run will build residue-embedding cache in data/ec_proteinshake/esm2_static_cache/
.venv/bin/python run_bioblobs_lightning.py --config-name baseline_example \
  encoders=esm2_static \
  datasets.split=random \
  datasets.test_mode=false \
  datasets.preprocessing.num_workers=8 \
  training.epochs=100 \
  training.batch_size=64 \
  training.num_workers=8 \
  encoders.precompute_device=cpu \
  wandb.job_name=ec_level1_random_esm2_static

.venv/bin/python run_bioblobs_lightning.py --config-name baseline_example \
  encoders=esm2_static \
  datasets.split=structure \
  datasets.test_mode=false \
  datasets.preprocessing.num_workers=8 \
  training.epochs=100 \
  training.batch_size=64 \
  training.num_workers=8 \
  encoders.precompute_device=cpu \
  wandb.job_name=ec_level1_structure_esm2_static
```

Notes:

- If you have a usable GPU for ESM2 cache generation, switch `encoders.precompute_device=cuda`
- `esm2_static` usually needs a smaller batch size than the structural encoders
- Outputs are written under `outputs/${wandb.job_name}/...`

## Gaps that currently block or trip runs

- ProteinShake supports `random`, `sequence`, and `structure`, but this repo currently only has local `random` and `structure` split folders under `data/ec_proteinshake/`. Prepare the `sequence` split before launching those runs.
- If you only set `training.num_workers=0`, preprocessing still uses `datasets.preprocessing.num_workers` from `conf/datasets/ec.yaml` (default `32`). In restricted environments that can fail during `ProcessPoolExecutor` startup; set `datasets.preprocessing.num_workers=1` for debugging or constrained runs.
