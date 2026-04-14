# Semi-Supervised Pretraining for Blob Consistency

## Problem

The BioBlobsPartitioner's `seed_selector` is initialized with random weights.
Different training seeds → different initial seed scores → different blob proposals
→ low cross-seed blob consistency.

### Past failures

**v0** (instance-level MIL): Gumbel-Softmax + max loss didn't train at all — MSE on
class indices doesn't scale past binary.

**v1** (encoder + seed_selector pretraining only): *Hurt* consistency after 80-epoch
downstream convergence (composite_jaccard 0.188 → 0.083). The alignment-only objective
corrupted the encoder's features for downstream classification.

## v2 idea: semi-supervised joint pretraining

Treat VenusX as **two subsets**:
- **10% labeled pool** — small subset where we use both protein-level AND residue-level
  labels (classification + alignment aux loss).
- **90% main set** — treat residue labels as unavailable; use only protein-level
  classification.

Pretrain the full BioBlobs pipeline on the 10% pool with both losses, then continue
training on the 90% main set with CE only (loaded from the pretrained checkpoint).
Compare downstream blob consistency across seeds with vs without the pretraining
phase.

This is a semi-supervised setup: only a small fraction of the data has expensive
residue annotations, but we want to leverage them to shape the full model before
the larger "classification-only" phase takes over.

## Data setup

Pool all 5 VenusX categories (Act, BindI, Evo, Motif, Dom, MF50 split) into one
unified dataset. Unify the InterPro label space across categories (one shared
token map).

From each category:
- 10% of train + 10% of val → **pretrain pool** (labeled)
- 90% of train + 90% of val → **main set** (treated as unlabeled)
- Test stays as test

Splits are deterministic (fixed random seed) so pretrain/main are never mixed.

## Pretraining (Phase 1)

```
VenusX 10% pool (pooled across categories)

Forward:
    batch → encoder → partitioner → decoder → logits [B, C_interpro]

Losses:
    L_CE        = CrossEntropy(logits, interpro_label)        # protein-level
    L_alignment = alignment of seed_logits with residue_target # seed-level aux
    L_spread    = spatial spread of top-K seeds                # seed-level aux
    L_part      = partitioner's internal sparsity term         # already wired

L_pretrain = L_CE + λ_align * L_alignment + λ_spread * L_spread + L_part
```

All weights updated. Save checkpoint at best val (pretrain_val = 10% of VenusX val).

## Main training (Phase 2)

```
VenusX 90% main set (pooled)

Load pretrained checkpoint:
    - encoder weights         ✓
    - partitioner weights     ✓ (seed_selector, seed_query, node_key)
    - decoder weights         ✓ (same InterPro label space)

Forward: same pipeline
Loss: L_CE only (residue labels pretended not to exist)
```

Save best checkpoint for each training seed.

## Consistency evaluation

Train 3 seeds for both conditions:
- **A: no_pretrain** — main training from random init, 90% main set only
- **B: pretrain → main** — 10% pretrain + 90% main with pretrained init

For each condition, export blob assignments on the test set. Run the blob
robustness analysis (per_protein metrics + Cohen's kappa) and compare.

Metrics to track:
- `pred_agree` — cross-seed agreement on the predicted InterPro label
- `top1_jaccard` — overlap of top-attention blob residue sets
- `composite_jaccard` — overlap of top-K blob residue sets
- `prediction_kappa` — Cohen's kappa on predictions
- Accuracy (sanity check: pretraining shouldn't tank accuracy)

## Hyperparameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `pretrain.epochs` | Phase 1 epochs | 40 |
| `pretrain.lr` | Phase 1 learning rate | 3e-4 |
| `pretrain.use_cosine_schedule` | Cosine decay | true |
| `pretrain.lambda_align` | Weight of residue alignment loss | 0.5 |
| `pretrain.lambda_spread` | Weight of spread loss | 0.1 |
| `pretrain.spread_margin` | Spread margin (Å) | 8.0 |
| `pretrain.batch_size` | Phase 1 batch | 64 |
| `main.epochs` | Phase 2 epochs | 80 |
| `main.lr` | Phase 2 learning rate | 1e-3 |
| `splits.pretrain_fraction` | Fraction of train for pretrain | 0.1 |
| `splits.pretrain_seed` | Seed for split selection | 42 |

## Implementation plan

### 1. Prepare VenusX categories (Dom, BindI, Evo, Motif)

Only Act is currently prepared. Run the existing `ensure_prepared_dataset()` via
the VenusX config to download + prepare each MF50 split. Writes to
`/home/shik2/BioBlobs/data/venusx_site_fragment/<target>/MF50/`.

### 2. Pooled dataset loader

New helper in `bioblobs/datasets/venusx_dataset.py` (or a new file):

```python
def load_pooled_venusx(data_dir, targets=("Act","BindI","Evo","Motif","Dom"),
                      split_strategy="MF50", pretrain_fraction=0.1, seed=42):
    """
    Load all VenusX categories and split into pretrain / main / test.

    Returns:
        pretrain: list of protein dicts (10% of train+val across categories)
        main_train: list of protein dicts (90% of train across categories)
        main_val: list of protein dicts (90% of val across categories)
        test: list of protein dicts (full test across categories)
        num_classes: unified InterPro count
    """
```

Unified InterPro token map: union of all categories' token maps, deduped.

### 3. pretrain_joint.py

Script that:
- Loads pooled VenusX via the new loader
- Builds full BioBlobs framework (encoder + partitioner + decoder)
- Trains on `pretrain` split with L_CE + λ_align * L_alignment + λ_spread * L_spread
- Needs seed_logits and valid_mask exposed from the partitioner — add to `extra`
- Saves full checkpoint at best pretrain_val

### 4. Modify BioBlobsPartitioner

- Expose `seed_logits` and `valid_mask` in batch_data so pipeline_ops.PartitionerOp
  can copy them to `extra` dict.
- Extend `pretrain_checkpoint` loading to include partitioner + decoder state_dicts,
  not just encoder.

### 5. Main training script

Wrap `run_bioblobs_mil.py` logic into a function that:
- Accepts a pre-built dataset (the 90% pooled main set)
- Loads pretrained checkpoint if provided
- Trains with CE only
- Saves best checkpoint per seed

### 6. Orchestration script

`scripts/run_semisupervised_experiment.py`:
- Runs Phase 1 pretraining once
- Runs Phase 2 main training 3 times (seeds 0/1/2) with the pretrained checkpoint
- Runs Phase 2 again 3 times from random init (baseline)
- Exports interpretability for all 6 runs
- Runs blob robustness analysis on both groups
- Prints comparison table

## Files to add / modify

| Action | Path |
|--------|------|
| new | `bioblobs/datasets/venusx_pooled.py` |
| new | `pretrain_joint.py` |
| new | `conf/pretrain_joint.yaml` |
| new | `scripts/run_semisupervised_experiment.py` |
| modify | `bioblobs/modules/partitioners/bioblobs.py` (expose seed_logits, load partitioner ckpt) |
| modify | `bioblobs/modules/pipeline_ops.py` (pass seed_logits/valid_mask to extra) |
| modify | `bioblobs_framework.py` (extend pretrain loading to partitioner + decoder) |
| delete | `pretrain_seed_selector.py` (obsolete, replaced by pretrain_joint.py) |

## Expected outcome

If semi-supervised pretraining works:
- Downstream accuracy: similar or slightly better than no_pretrain (residue aux loss
  should help features)
- Consistency: improved across all metrics (pred_agree, composite_jaccard, kappa)

If it doesn't help:
- At least tells us that the consistency issue is intrinsic to the BioBlobsPartitioner's
  architecture, not a "bad initialization" problem. Then we can pivot to architectural
  changes (freeze seed_selector, different seed scoring, etc.)
