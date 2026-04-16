# Running the Semi-Supervised Consistency Experiment

End-to-end instructions for reproducing the blob consistency comparison.
All data is streamed from disk in shards — RAM usage is bounded regardless
of dataset size.

## Prerequisites

- Python 3.12
- GPU with ~16GB free VRAM
- ~50GB free disk for VenusX data + shards

## Step 0: Set up environment

```bash
cd /path/to/BioBlobs
uv venv .venv --python 3.12
source .venv/bin/activate
uv pip install torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 \
  --index-url https://download.pytorch.org/whl/cu128
uv pip install torch_geometric
uv pip install pyg_lib torch_scatter torch_sparse torch_cluster torch_spline_conv \
  -f https://data.pyg.org/whl/torch-2.7.0+cu128.html
uv pip install -r requirements.txt
```

## Step 1: Prepare VenusX datasets

Downloads PDBs from HuggingFace and creates split CSVs + token maps.
By default data lands in `./data/`. Override with `datasets.data_dir=<path>`.

```bash
for target in Act BindI Dom Evo Motif; do
  echo "=== Preparing $target ==="
  python run_prepare_venusx_site_fragment.py \
    datasets.target=$target \
    datasets.test_mode=false
done
```

**Expected sizes** (MF50 split):

| Target | Train  | Val    | Test   |
|--------|--------|--------|--------|
| Act    | 100    | 100    | 100    |
| BindI  | 1,640  | 205    | 205    |
| Dom    | 84,422 | 10,547 | 10,549 |
| Evo    | 10,381 | 1,297  | 1,297  |
| Motif  | 2,006  | 251    | 251    |

Dom takes 30+ minutes (18k PDBs). Some source rows fail validation and are
skipped with a warning — this is expected.

**Verify:**
```bash
for t in Act BindI Dom Evo Motif; do
  f=./data/venusx_site_fragment/$t/MF50/train_split.csv
  [ -f "$f" ] && echo "$t: $(wc -l < $f) train ✓" || echo "$t: NOT READY"
done
```

## Step 2: Joint pretraining (Phase 1)

Pretrain the full BioBlobs pipeline on a 10% labeled pool with:
- Cross-entropy on InterPro labels (keeps encoder features useful for classification)
- Residue-level alignment loss (biases seed_selector toward annotated residues)
- Seed spread loss (pushes top-K seeds apart spatially)

Data is loaded one target at a time and written to streaming shards on disk.
The full 98k-sample dataset never sits in RAM.

```bash
python pretrain_joint.py \
  pretrain.epochs=40 \
  pretrain.checkpoint_path=./pretrained/joint.pt
```

**To exclude Dom** (faster, ~14k samples instead of 98k):
```bash
python pretrain_joint.py \
  'pretrain.targets=[Act,BindI,Evo,Motif]' \
  pretrain.epochs=40 \
  pretrain.checkpoint_path=./pretrained/joint_4cat.pt
```

**Outputs** (all under `./pretrained/`):
- `joint.pt` — checkpoint with encoder + partitioner + decoder state_dicts
- `shards/manifest.json` — streaming shard index for all 5 splits
- `shards/{split}/shard_XXXX.pt` — per-shard data files
- `pooled_token_map.json` — unified InterPro → class-index mapping
- `resolved_config.yaml` — fully resolved Hydra config for downstream use

## Step 3: Main training (Phase 2)

Train on the 90% main pool (CE only). Run 3 seeds per group.

```bash
PRETRAIN_DIR=./pretrained                            # or wherever Step 2 wrote
MANIFEST=$PRETRAIN_DIR/shards/manifest.json
CONFIG=$PRETRAIN_DIR/resolved_config.yaml
NUM_CLASSES=$(python -c "
import json; print(len(json.load(open('$PRETRAIN_DIR/pooled_token_map.json'))['1']))
")

# ── Group A: no pretraining (random init) ──────────────────────────
for seed in 0 1 2; do
  python main_train_pooled.py \
    --shards-manifest $MANIFEST \
    --num-classes $NUM_CLASSES \
    --seed $seed \
    --epochs 40 \
    --batch-size 128 \
    --output-dir ./outputs/consistency/no_pretrain/seed_$seed \
    --config-template $CONFIG
done

# ── Group B: with pretrained init ──────────────────────────────────
for seed in 0 1 2; do
  python main_train_pooled.py \
    --shards-manifest $MANIFEST \
    --num-classes $NUM_CLASSES \
    --seed $seed \
    --epochs 40 \
    --batch-size 128 \
    --pretrain-ckpt $PRETRAIN_DIR/joint.pt \
    --output-dir ./outputs/consistency/pretrain/seed_$seed \
    --config-template $CONFIG
done
```

## Step 4: Interpretability export

Export per-protein blob assignments for each checkpoint. Uses streaming
shards so RAM stays bounded.

```bash
TOKEN_MAP=$PRETRAIN_DIR/pooled_token_map.json

for group in no_pretrain pretrain; do
  for seed in 0 1 2; do
    TRAIN_DIR=./outputs/consistency/$group/seed_$seed
    CKPT=$(ls $TRAIN_DIR/best-*.ckpt | head -1)
    python scripts/export_pooled_interpretability.py \
      --config $TRAIN_DIR/resolved_config.yaml \
      --checkpoint $CKPT \
      --shards-manifest $MANIFEST \
      --token-map $TOKEN_MAP \
      --num-classes $NUM_CLASSES \
      --split main_val \
      --output-dir ./outputs/consistency/$group/seed_$seed/exports \
      --device auto
  done
done
```

## Step 5: Blob robustness analysis

Compare blob consistency across seeds within each group.

```bash
for group in no_pretrain pretrain; do
  python bioblobs/analysis/run_blob_robustness.py \
    --export-dirs \
      ./outputs/consistency/$group/seed_0/exports \
      ./outputs/consistency/$group/seed_1/exports \
      ./outputs/consistency/$group/seed_2/exports \
    --split val \
    --output-dir ./outputs/consistency/$group/robustness
done
```

## Step 6: Compare

```bash
python -c "
import json
print(f\"{'Metric':<25} {'no_pretrain':>12} {'pretrain':>12} {'delta':>10}\")
print('-' * 62)
for group in ('no_pretrain', 'pretrain'):
    agg = json.load(open(f'./outputs/consistency/{group}/robustness/aggregate_summary.json'))['overall']
    kappa = json.load(open(f'./outputs/consistency/{group}/robustness/prediction_kappa.json'))
    globals()[group] = {**{k: agg[k]['mean'] for k in ('pred_agree','top1_jaccard','composite_jaccard')}, 'kappa': kappa['kappa_mean']}
for k in ('pred_agree', 'top1_jaccard', 'composite_jaccard', 'kappa'):
    a, b = no_pretrain[k], pretrain[k]
    print(f'{k:<25} {a:>12.4f} {b:>12.4f} {b-a:>+9.4f}')
"
```

## All-in-one orchestrator

Steps 2–5 in one command:

```bash
python scripts/run_semisupervised_experiment.py \
  --output-dir ./outputs/semisupervised \
  --main-epochs 40 \
  --num-seeds 3
```

To exclude Dom (faster):
```bash
python scripts/run_semisupervised_experiment.py \
  --output-dir ./outputs/semisupervised \
  --main-epochs 40 \
  --num-seeds 3 \
  --pretrain-overrides 'pretrain.targets=[Act,BindI,Evo,Motif]'
```

## Key files

| File | Role |
|------|------|
| `pretrain_joint.py` | Phase 1: joint pretraining with CE + alignment aux loss |
| `main_train_pooled.py` | Phase 2: main training on streaming shards |
| `scripts/export_pooled_interpretability.py` | Phase 3: export blob assignments |
| `scripts/run_semisupervised_experiment.py` | All-in-one orchestrator |
| `bioblobs/datasets/venusx_pooled.py` | Pooled loader + `stream_pool_to_shards` |
| `bioblobs/datasets/streaming_dataset.py` | `ShardedStreamingDataset` + `ShardBatchSampler` |
| `conf/pretrain_joint.yaml` | Hydra config for pretraining |
