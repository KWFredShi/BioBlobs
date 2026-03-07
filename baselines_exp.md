# Baseline experiments on `proteinshake_ec` (EC level 1)

Scope: encoder + mean pooling + MLP decoder only, using W&B sweep tuning followed by fixed-seed evaluation.

## What is runnable today

- Dataset path in this repo: `data/ec_proteinshake/`
- Task setting: `datasets.dataset_name=ec` (currently EC level 1)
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

## Hyperparameter sweep for `gvp` on EC random split

Use the dedicated sweep preset in two steps.

1. Create the sweep on a login node or in an interactive shell:

```bash
.venv/bin/wandb sweep conf/sweeps/baseline_gvp_ec_random.yaml
```

This prints a sweep id in the form `ENTITY/PROJECT/SWEEP_ID`.

2. Submit one or more sweep-agent jobs:

```bash
SWEEP_ID=<ENTITY/PROJECT/SWEEP_ID> \
sbatch sbatch_files/baseline_gvp_sweep_agent.sh
```

To run multiple agents in parallel, submit the same sbatch file multiple times. Each job runs one W&B agent process on one GPU.

The remaining sbatch file for tuning is:

- `sbatch_files/baseline_gvp_sweep_agent.sh`

Default sweep behavior:

- Base config: `baseline_example`
- Fixed sweep budget: `training.epochs=40`
- Metric: `best_val_acc`
- Search method: bayes + HyperBand early termination
- Run cap: `12`

Sweep pool:

- `training.lr`: log-uniform `[1e-4, 3e-3]`
- `training.batch_size`: `[64, 128]`
- `training.weight_decay`: `[0.0, 1e-5, 1e-4]`
- `training.warmup_epochs`: `[0, 5]`
- `encoders.drop_rate`: `[0.0, 0.1, 0.2]`
- `decoders.drop_rate`: `[0.0, 0.1, 0.2]`
- `encoders.num_layers`: `[2, 3, 4]`

Each sweep run logs:

- `best_val_acc`
- `best_val_loss`
- `test_acc`
- `test_loss`
- `best_checkpoint_path`
- `resolved_cfg` in W&B config for later export/reuse

## Fixed-seed evaluation from the best sweep run

After the sweep finishes, evaluate the best hyperparameters with fixed seeds `0`, `1`, `2`:

```bash
SWEEP_ID=<ENTITY/PROJECT/SWEEP_ID> \
NUM_RUNS=3 \
sbatch sbatch_files/baseline_gvp_seed_eval.sh
```

`num_runs` can only be `1`, `2`, or `3`, mapped to:

- `1 -> [0]`
- `2 -> [0, 1]`
- `3 -> [0, 1, 2]`

The remaining sbatch file for seed evaluation is:

- `sbatch_files/baseline_gvp_seed_eval.sh`

Optional overrides can be passed through the sbatch environment. Example:

```bash
SWEEP_ID=<ENTITY/PROJECT/SWEEP_ID> \
NUM_RUNS=3 \
EXTRA_OVERRIDES='training.epochs=100 training.batch_size=128' \
sbatch sbatch_files/baseline_gvp_seed_eval.sh
```

Outputs are written under:

- `outputs/best_configs/<experiment_id>/<sweep_id>/best_config.yaml`
- `outputs/seed_runs/<experiment_id>/<sweep_id>/summary.json`
- `outputs/seed_runs/<experiment_id>/<sweep_id>/summary.csv`

The seed summary reports:

- per-seed `best_val_acc`, `best_val_loss`, `test_acc`, `test_loss`
- aggregate `best_val_acc mean/std`
- aggregate `test_acc mean/std`
- aggregate `test_loss mean/std`

Primary reported result: `test_acc mean +- std`

## Gaps that currently block or trip runs

- ProteinShake supports `random`, `sequence`, and `structure`, but this repo currently only has local `random` and `structure` split folders under `data/ec_proteinshake/`. Prepare the `sequence` split before launching those runs.
- If you only set `training.num_workers=0`, preprocessing still uses `datasets.preprocessing.num_workers` from `conf/datasets/ec.yaml` (default `32`). In restricted environments that can fail during `ProcessPoolExecutor` startup; set `datasets.preprocessing.num_workers=1` for debugging or constrained runs.
