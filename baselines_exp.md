# Baseline Experiments on `proteinshake_ec` (EC level 1)

Scope: encoder + mean pooling + MLP decoder only, using W&B sweep tuning followed by fixed-seed evaluation.

## What is runnable today

- Dataset path in this repo: `data/ec_proteinshake/`
- Task setting: `datasets.dataset_name=ec` (currently EC level 1)
- Available local splits: `random`, `structure`
- Current class count at EC level 1: `7`
- Current W&B defaults used by the baseline scripts: entity `xwang38438`, project `BioBlobs`

Split sizes already present in `data/ec_proteinshake/`:

- `random`: train `14042`, val `780`, test `781`
- `structure`: train `11488`, val `1496`, test `1560`

## Important config rules

- Use `run_bioblobs_lightning.py --config-name baseline_example` for single runs.
- Encoder selection is defined by `encoders=<name>` / `cfg.encoders.name`.
- `training.num_workers` only controls the PyG dataloaders.
- PDB parsing / preprocessing workers are controlled separately by `datasets.preprocessing.num_workers`.
- If you change `datasets.edge_types`, clear `data/ec_proteinshake/cache/` before rerunning.
- Static ESM2 runs require a warmed cache under `data/ec_proteinshake/esm2_static_cache/` before any sweep agents or seed-eval jobs start.

## Experiment matrix

| Experiment | Sweep preset | Notes |
| --- | --- | --- |
| `ec/random/gvp` | `conf/sweeps/baseline_gvp_ec_random.yaml` | Existing workflow, still supported |
| `ec/structure/gvp` | `conf/sweeps/baseline_gvp_ec_structure.yaml` | New |
| `ec/random/gearnet` | `conf/sweeps/baseline_gearnet_ec_random.yaml` | New |
| `ec/structure/gearnet` | `conf/sweeps/baseline_gearnet_ec_structure.yaml` | New |
| `ec/random/gearnet_edge` | `conf/sweeps/baseline_gearnet_edge_ec_random.yaml` | New |
| `ec/structure/gearnet_edge` | `conf/sweeps/baseline_gearnet_edge_ec_structure.yaml` | New |
| `ec/random/esm2_static` | `conf/sweeps/baseline_esm2_static_ec_random.yaml` | Warm cache first |
| `ec/structure/esm2_static` | `conf/sweeps/baseline_esm2_static_ec_structure.yaml` | Warm cache first |

## Sweep behavior

All baseline sweep presets use:

- Base config: `baseline_example`
- Search method: bayes + HyperBand early termination
- Metric: `best_val_acc`
- Run cap: `12`
- Fixed sweep budget: `training.epochs=40`
- Shared sweep knobs:
  - `training.lr`: log-uniform `[1e-4, 3e-3]`
  - `training.batch_size`: `[64, 128]`
  - `training.weight_decay`: `[0.0, 1e-5, 1e-4]`
  - `training.warmup_epochs`: `[0, 5]`
  - `decoders.drop_rate`: `[0.0, 0.1, 0.2]`

Encoder-specific sweep knobs:

- `gvp`: `encoders.drop_rate` `[0.0, 0.1, 0.2]`, `encoders.num_layers` `[2, 3]`
- `gearnet`: `encoders.drop_rate` `[0.0, 0.1, 0.2]`, `encoders.num_layers` `[5, 6]`
- `gearnet_edge`: `encoders.drop_rate` `[0.0, 0.1, 0.2]`, `encoders.num_layers` `[5, 6]`
- `esm2_static`: no encoder architecture sweep knobs, and `encoders.precompute_missing=false`

Each sweep run logs:

- `best_val_acc`
- `best_val_loss`
- `test_acc`
- `test_loss`
- `best_checkpoint_path`
- `resolved_cfg` in W&B config for later export and seed-eval reuse

## Generic sweep workflow

1. Create the sweep on a login node or in an interactive shell:

```bash
.venv/bin/wandb sweep conf/sweeps/baseline_gearnet_ec_structure.yaml
```

This prints a sweep id in the form `ENTITY/PROJECT/SWEEP_ID`.

2. Submit one or more sweep-agent jobs:

```bash
SWEEP_ID=xwang38438/BioBlobs/<SWEEP_ID> \
sbatch sbatch_files/baseline_sweep_agent.sh
```

Short-id form also works:

```bash
WANDB_ENTITY=xwang38438 \
SWEEP_ID=<SWEEP_ID> \
sbatch sbatch_files/baseline_sweep_agent.sh
```

Direct-shell form:

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/wandb agent xwang38438/BioBlobs/<SWEEP_ID>
```

To run multiple agents in parallel, submit the same sbatch file multiple times. Each job launches one W&B agent process on one GPU.

Legacy note:

- `sbatch_files/baseline_gvp_sweep_agent.sh` still works for the original `ec/random/gvp` flow.

## ESM2 cache warmup

Before launching either ESM2 sweep preset, warm the static embedding cache for the matching dataset split.

Random split:

```bash
DATASET_SPLIT=random \
sbatch sbatch_files/baseline_esm2_cache_warmup.sh
```

Structure split:

```bash
DATASET_SPLIT=structure \
sbatch sbatch_files/baseline_esm2_cache_warmup.sh
```

Optional overrides can be passed through the warmup sbatch environment. Example:

```bash
DATASET_SPLIT=random \
PRECOMPUTE_DEVICE=cuda \
EXTRA_OVERRIDES='datasets.preprocessing.num_workers=8 encoders.max_batch_tokens=4096' \
sbatch sbatch_files/baseline_esm2_cache_warmup.sh
```

Direct-shell form:

```bash
.venv/bin/python run_prepare_esm2_cache.py \
  --config-name baseline_example \
  --compose-override encoders=esm2_static \
  --compose-override datasets.split=random \
  --compose-override encoders.precompute_missing=true \
  --compose-override encoders.precompute_device=cuda
```

Expected outputs after warmup:

- `data/ec_proteinshake/esm2_static_cache/<cache_key>/metadata.json`
- `data/ec_proteinshake/esm2_static_cache/<cache_key>/train/*.pt`
- `data/ec_proteinshake/esm2_static_cache/<cache_key>/val/*.pt`
- `data/ec_proteinshake/esm2_static_cache/<cache_key>/test/*.pt`

## Fixed-seed evaluation from the best sweep run

After a sweep finishes, evaluate the best hyperparameters with fixed seeds `0`, `1`, `2`:

```bash
SWEEP_ID=xwang38438/BioBlobs/<SWEEP_ID> \
NUM_RUNS=3 \
sbatch sbatch_files/baseline_seed_eval.sh
```

Short-id form also works:

```bash
WANDB_ENTITY=xwang38438 \
SWEEP_ID=<SWEEP_ID> \
NUM_RUNS=3 \
sbatch sbatch_files/baseline_seed_eval.sh
```

Direct-shell form:

```bash
.venv/bin/python run_baseline_seed_runs.py \
  --sweep-id xwang38438/BioBlobs/<SWEEP_ID> \
  --num-runs 3
```

Optional seed-eval overrides can be passed through the sbatch environment. Example:

```bash
SWEEP_ID=xwang38438/BioBlobs/<SWEEP_ID> \
NUM_RUNS=3 \
EXTRA_OVERRIDES='training.epochs=100 training.batch_size=128' \
sbatch sbatch_files/baseline_seed_eval.sh
```

Legacy note:

- `sbatch_files/baseline_gvp_seed_eval.sh` still works for the original `ec/random/gvp` flow.

Best-run selection rule used by `run_baseline_seed_runs.py`:

- only runs with W&B state `finished` are considered
- primary ranking metric: highest `best_val_acc`
- tie-break 1: lower `best_val_loss`
- tie-break 2: later run update time

The selected run is exported to:

- `outputs/best_configs/<experiment_id>/<sweep_id>/best_config.yaml`
- `outputs/best_configs/<experiment_id>/<sweep_id>/best_run_metadata.json`

`num_runs` can only be `1`, `2`, or `3`, mapped to:

- `1 -> [0]`
- `2 -> [0, 1]`
- `3 -> [0, 1, 2]`

The seed summary reports:

- per-seed `best_val_acc`, `best_val_loss`, `test_acc`, `test_loss`
- aggregate `best_val_acc mean/std`
- aggregate `test_acc mean/std`
- aggregate `test_loss mean/std`
- resolved `training`, `encoders`, and `decoders` hyperparameters from the selected best config

Primary reported result: `test_acc mean +- std`

## Stop a running sbatch job

List your running Slurm jobs first:

```bash
squeue -u "$USER"
```

You can then stop a specific job by job id:

```bash
scancel <JOB_ID>
```

Useful job-name filters:

```bash
scancel -u "$USER" -n bb_baseline_sweep
scancel -u "$USER" -n bb_baseline_seed
scancel -u "$USER" -n bb_esm2_warm
```

Legacy GVP-specific filters still work:

```bash
scancel -u "$USER" -n bb_gvp_sweep
scancel -u "$USER" -n bb_gvp_seed
```

If you want to stop everything from this project in one shot, inspect `squeue -u "$USER"` carefully first, then cancel only the jobs you do not want to keep.

## Gaps that currently block or trip runs

- ProteinShake supports `random`, `sequence`, and `structure`, but this repo currently only has local `random` and `structure` split folders under `data/ec_proteinshake/`. Prepare the `sequence` split before launching those runs.
- If you only set `training.num_workers=0`, preprocessing still uses `datasets.preprocessing.num_workers` from `conf/datasets/ec.yaml` (default `32`). In restricted environments that can fail during `ProcessPoolExecutor` startup; set `datasets.preprocessing.num_workers=1` for debugging or constrained runs.
- The ESM2 warmup step needs access to the configured Hugging Face model weights before the cache can be created the first time.
