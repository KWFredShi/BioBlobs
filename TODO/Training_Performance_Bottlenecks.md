# Training Performance Bottlenecks and Solutions

Profiled on NVIDIA H100 with the benchmark script `test_scripts/bench_bioblobs_pipeline.py`.

Two pipeline variants evaluated:
- **Pipeline A:** ESM2-static (pass-through) + BioBlobsPartitioner + MIL Decoder
- **Pipeline B:** GearNet-ESM encoder + BioBlobsPartitioner + MIL Decoder

---

## Baseline profiling results (batch_size=128, num_blobs=5, GPU)

### Pipeline A: ESM2-static + BioBlobsPartitioner + MIL

| Stage | mean (ms) | % of forward |
|-------|-----------|--------------|
| encoder | 0.01 | 0% (pass-through) |
| partitioner | 10.1 | 25.5% |
| mil_decoder | 15.7 | 39.7% |
| backward | 13.8 | 34.8% |
| **full_iteration** | **168.7** | |

### Pipeline B: GearNet-ESM + BioBlobsPartitioner + MIL

| Stage | mean (ms) | % of forward |
|-------|-----------|--------------|
| data_collate | 68.1 | 25.5% |
| encoder | 59.1 | 22.1% |
| partitioner | 11.0 | 4.1% |
| mil_decoder | 17.2 | 6.4% |
| backward | 111.9 | 41.9% |
| **full_iteration** | **764.0** | |

---

## Benchmark-backed progress

Shared H100 benchmark command for the benchmark-backed fixes:
```bash
.venv/bin/python test_scripts/bench_bioblobs_pipeline.py \
  --pipeline esm2 \
  --batch-size 128 \
  --warmup 5 \
  --iters 20 \
  --num-blobs 5 \
  --num-classes 10 \
  --seed 42 \
  --device cuda
```

### Bottleneck 4: Python loops in MIL Decoder - Fixed

Fixed in `bioblobs/modules/decoders/mil_decoder.py` by:
- taking a fixed-K reshape fast path when `blob_batch` already matches the regular
  BioBlobs layout
- replacing Python blob counting with `torch.bincount`
- using a vectorized fallback pack path for generic MIL batches

One-time controlled before/after comparison on H100 used the shared command above for
the pre-fix decoder and the patched decoder.

| Stage | pre-fix mean (ms) | post-fix mean (ms) |
|-------|-------------------|--------------------|
| encoder | 0.01 | 0.01 |
| partitioner | 10.52 | 10.37 |
| mil_decoder | 16.56 | 0.81 |
| backward | 14.11 | 4.26 |
| **full_iteration** | **163.57** | **136.72** |

Controlled improvement for this fix:
- `mil_decoder`: `16.56 -> 0.81 ms` (`-95.1%`)
- `full_iteration`: `163.57 -> 136.72 ms` (`-16.4%`)

For the remaining bottlenecks, we can compare against the initial baseline profiling
results above instead of repeating a pre-fix rerun each time.

---

### Bottleneck 8: Double forward through MIL head - Fixed

Fixed by:
- adding `return_instance_predictions: false` to `conf/decoders/mil.yaml`
- skipping per-blob logits/probabilities during normal training
- enabling per-blob logits only in post-hoc evaluation
- deriving post-hoc blob logits from the same `instance_features` used by the bag path

Current H100 rerun after the `#4` and `#8` decoder fixes used the shared command above.

| Stage | current mean (ms) |
|-------|-------------------|
| encoder | 0.01 |
| partitioner | 10.49 |
| mil_decoder | 0.68 |
| backward | 5.01 |
| **full_iteration** | **136.97** |

Compared with the post-`#4` rerun:
- `mil_decoder`: `0.81 -> 0.68 ms` (`-16.0%`)
- `full_iteration`: stayed about the same (`136.72 -> 136.97 ms`), which is within
  expected run-to-run noise

---

### Bottleneck 3: Dense pairwise distance in partitioner - Fixed

Fixed by:
- replacing the broadcasted `torch.norm(seed - node)` path with `torch.cdist(...)`
- explicitly using `compute_mode="use_mm_for_euclid_dist"`
- zeroing masked node coordinates before distance evaluation so invalid nodes stay inert

Current H100 rerun after the `#3`, `#4`, and `#8` fixes used the shared command above.

| Stage | current mean (ms) |
|-------|-------------------|
| encoder | 0.01 |
| partitioner | 10.22 |
| mil_decoder | 0.65 |
| backward | 4.87 |
| **full_iteration** | **135.31** |

Compared with the post-`#8` rerun:
- `partitioner`: `10.49 -> 10.22 ms` (`-2.6%`)
- `full_iteration`: `136.97 -> 135.31 ms` (`-1.2%`)

The shared benchmark captures a modest wall-clock gain here. The larger benefit of this
change is avoiding the broadcasted `[B, K, N, 3]` intermediate, which reduces memory
pressure even when stage time only moves slightly.

---

### Bottleneck 2: `to_dense_batch` padding waste - Fixed

Fixed by:
- adding `LengthBucketBatchSampler` in `bioblobs/datasets/bucket_sampler.py`
- threading optional loader bucketing config through `create_dataloader(...)`
- exposing `training.bucket_by_size`, `bucket_shuffle_batches`,
  `bucket_drop_last`, and `bucket_seed`
- benchmarking a real EC training epoch with
  `test_scripts/bench_ec_epoch_bucketing.py`

Measured on the `data/ec_proteinshake` random-split setting with separate
fresh-process runs:

```bash
.venv/bin/python test_scripts/bench_ec_epoch_bucketing.py \
  --device cuda \
  --mode standard \
  --json-output outputs/benchmarks/ec_epoch_standard.json

.venv/bin/python test_scripts/bench_ec_epoch_bucketing.py \
  --device cuda \
  --mode bucketed \
  --json-output outputs/benchmarks/ec_epoch_bucketed.json
```

| Mode | epoch (s) | mean step (ms) | batches | mean max_nodes | mean total_nodes | pad_x | pad_% |
|------|-----------|----------------|---------|----------------|------------------|-------|-------|
| standard | 12.16 | 86.43 | 110 | 1181.9 | 38492.8 | 3.899 | 73.0% |
| bucketed | 11.23 | 82.05 | 110 | 316.8 | 38492.8 | 1.022 | 1.9% |

Compared with standard batching on the same dataset:
- `mean max_nodes`: `1181.9 -> 316.8` (`-73.2%`)
- `pad_x`: `3.899 -> 1.022` (`-73.8%`)
- `pad_%`: `73.0% -> 1.9%`
- `mean step`: `86.43 ms -> 82.05 ms` (`-5.1%`)
- `epoch`: `12.16 s -> 11.23 s` (`-7.6%`)

This fix delivers the expected padding reduction very clearly. The wall-clock gain is
more modest than the raw padding drop because the epoch still includes non-padding costs
such as data movement, model compute outside the dense padded region, and optimizer work.

---

## Summary: Priority ordering

| # | Bottleneck | Est. impact | Fix difficulty |
|---|-----------|-------------|----------------|
| 1 | Sequential seed selection loop | High (serializes GPU) | Medium |
| 2 | `to_dense_batch` padding waste (fixed) | High (scales with outliers) | Low (bucket batching) |
| 3 | Dense pairwise distance (fixed) | High (memory + compute) | Medium |
| 4 | Python loops in MIL decoder (fixed) | Medium-High (easy win) | Very Low |
| 5 | Per-protein ESM2 disk I/O | High (I/O bound) | Medium |
| 6 | Redundant dense intermediates | Medium | Medium |
| 7 | Graph construction in featurizer | Medium | Low (caching) |
| 8 | Double MIL forward (fixed) | Low | Very Low |

The decoder-side low-hanging fruit (#4 and #8) is now fixed, and the dense distance path
in `#3` is fixed as well. `#2` is now fixed too, so the highest-impact remaining fix is
likely `#1` (parallel seed selection), followed by the remaining data-path work such as
`#5` and `#7`.

---

## Bottleneck #4 (Fixed): Python loops in MIL Decoder

**File:** `bioblobs/modules/decoders/mil_decoder.py`

**Status:** Fixed on 2026-04-11.

**Problem:** `_prepare_mil_batch()` (lines 438-446) uses a Python for-loop over every
protein in the batch to scatter blob features into a padded tensor:

```python
for i in range(batch_size):
    blob_idx = (blob_batch == i).nonzero(as_tuple=True)[0]
    ...
    padded[i, :n] = blob_features[blob_idx[:n]]
```

Similarly, `forward()` (lines 388-393) loops again just to count blobs:

```python
num_blobs = torch.tensor(
    [(blob_batch == i).sum().item() for i in range(batch_size)], ...
)
```

For BioBlobs batches, the partitioner emits a fixed blob budget in a regular graph-major
layout, so the padding step can be handled without Python loops. For generic MIL batches,
the pack step can still be vectorized without assuming fixed K.

**Implemented solution:** Use a fixed-K fast path when the batch layout is regular, and
otherwise use a vectorized fallback. Blob counts now use tensor ops instead of Python:

```python
# Fast path for regular BioBlobs layout
padded = blob_features.reshape(batch_size, num_blobs_per_protein, D)

# Count blobs without a Python loop
num_blobs = torch.bincount(blob_batch)
```

**Measured impact:** In the one-time controlled comparison above, `mil_decoder` dropped
from `16.56 ms` to `0.81 ms` at `batch_size=128`, `num_blobs=5`.

---

## Bottleneck #8 (Fixed): Double forward through MIL head

**Files:** `bioblobs/modules/decoders/mil_decoder.py`, `conf/decoders/mil.yaml`,
`bioblobs/analysis/posthoc_blob_interpretability.py`

**Status:** Fixed on 2026-04-11.

**Problem:** `MILDecoder.forward()` (lines 373-375) calls `self.mil_head()` and then
immediately calls `self.mil_head.get_instance_predictions()`, which re-runs
`instance_scorer` and `classifier` a second time on the same input:

```python
logits, attention_weights, blob_corr = self.mil_head(padded_features, mask)
instance_logits, instance_probabilities = (
    self.mil_head.get_instance_predictions(padded_features, mask)
)
```

**Implemented solution:** Add a decoder-level flag `return_instance_predictions` and
leave it `false` for normal training. Post-hoc analysis explicitly turns it on after
training. When enabled, per-blob logits are derived from the same `instance_features`
used by the bag-level prediction path.

```python
# Training default
return_instance_predictions: false

# Post-hoc analysis
cfg.decoders.return_instance_predictions = True
```

**Measured impact:** After this change, the current H100 rerun with `#4` and `#8`
fixed measured `mil_decoder = 0.68 ms` and `full_iteration = 136.97 ms` at
`batch_size=128`, `num_blobs=5`. Relative to the post-`#4` rerun, `mil_decoder`
dropped from `0.81 ms` to `0.68 ms`.

---

## Bottleneck #2 (Fixed): `to_dense_batch` padding waste

**Files:** `bioblobs/datasets/proteinshake_dataset.py`,
`bioblobs/datasets/bucket_sampler.py`, `conf/training/baseline.yaml`

**Status:** Fixed on 2026-04-11.

**Problem:** `_compute_dense_inputs()` (lines 147-163) calls `to_dense_batch` which pads
all proteins in the batch to the length of the longest one. With protein sizes ranging
30-800 residues, a single large outlier forces all graphs to pad to max_nodes=800.
All downstream operations (einsum, distance, masks) operate on this padded shape
`[B, max_nodes, D]`.

**Solution:** Use bucket batching in the DataLoader — sort proteins by size and group
similarly-sized proteins into batches. This minimizes the gap between actual sizes and
the padded max_nodes.

Implementation sketch (in DataLoader sampler):
```python
# Sort dataset indices by protein size, then chunk into batches
sorted_indices = sorted(range(len(dataset)), key=lambda i: dataset[i].num_nodes)
batches = [sorted_indices[i:i+batch_size] for i in range(0, len(sorted_indices), batch_size)]
random.shuffle(batches)  # shuffle batch order, not intra-batch order
```

**Implemented solution:** Add a length-aware batch sampler and enable it through the
training config:

```python
batch_sampler = LengthBucketBatchSampler(
    node_counts,
    batch_size,
    shuffle=shuffle and bucket_shuffle_batches,
    drop_last=bucket_drop_last,
    seed=bucket_seed,
)
return DataLoader(dataset, num_workers=num_workers, batch_sampler=batch_sampler)
```

The loader defaults remain unchanged unless `training.bucket_by_size=true` is enabled.

**Measured impact:** On the `data/ec_proteinshake` random-split setting with the
one-epoch benchmark script, bucketed batching cut the average padded `max_nodes`
from `1181.9` to `316.8` and reduced padding waste from `73.0%` to `1.9%`.
That translated into a modest but real wall-clock improvement:
`86.43 ms -> 82.05 ms` mean step time and `12.16 s -> 11.23 s` for the measured
epoch.

---

## Bottleneck #3 (Fixed): Dense pairwise distance in partitioner

**File:** `bioblobs/modules/partitioners/bioblobs.py`

**Status:** Fixed on 2026-04-11.

**Problem:** Lines 236-239 compute a full `[B, K, max_nodes]` distance tensor via
broadcast subtraction:

```python
distances = torch.norm(
    hard_seed_coords.unsqueeze(2) - dense_coords.unsqueeze(1), dim=-1
)
```

This creates a `[B, K, max_nodes, 3]` intermediate before reducing. Most distances
exceed `seed_radius` and are immediately discarded by the mask on line 243.

**Implemented solution:** Use `torch.cdist` and request the matrix-multiply Euclidean
path explicitly:

```python
masked_dense_coords = torch.where(
    valid_mask.unsqueeze(-1),
    dense_coords,
    torch.zeros_like(dense_coords),
)
distances = torch.cdist(
    hard_seed_coords,
    masked_dense_coords,
    compute_mode="use_mm_for_euclid_dist",
)
```

This avoids materializing the full `[B, K, N, 3]` intermediate and uses the faster
Euclidean matrix-multiply path on the benchmarked H100 setup.

**Measured impact:** In the current H100 rerun, `partitioner` improved from `10.49 ms`
to `10.22 ms` and `full_iteration` improved from `136.97 ms` to `135.31 ms`. The bigger
benefit of this change is reduced memory pressure, which the benchmark script does not
report directly.

---

## Bottleneck #6 (Medium): Fuse redundant mask/dense operations

**File:** `bioblobs/modules/partitioners/bioblobs.py`

**Problem:** The forward pass (lines 226-278) creates ~10 separate `[B, K, max_nodes]`
tensors that live simultaneously during the forward pass:

- `seed_assign_st`, `scores`, `distances`, `candidate_mask`, `seed_one_hot`,
  `proximity`, `score_logits`, `membership_soft`, `assignment_matrix`

Several can be fused or eliminated:

1. `proximity` and `score_logits` can be computed in-place
2. `seed_one_hot` via `F.one_hot` creates a dense `[B, K, max_nodes]` tensor just to
   mark K positions — better done with scatter
3. Multiple `* candidate_mask.float()` and `* valid_mask.unsqueeze(1).float()` can be
   combined into a single mask application

**Solution:** Fuse the membership computation into fewer operations:

```python
# Combine score_logits = scores + proximity_bias * proximity in-place
scores.add_(self.proximity_bias * proximity)
# Apply sigmoid + mask in one step
membership_soft = torch.sigmoid(scores / membership_tau) * candidate_mask.float()
# Use scatter_ instead of F.one_hot for seed positions
membership_soft.scatter_(2, safe_seed_indices.unsqueeze(-1), 1.0)
```

**Expected impact:** ~20-30% memory reduction in partitioner, modest speed gain.

---

## Bottleneck #1 (Medium): Sequential seed selection loop

**File:** `bioblobs/modules/partitioners/bioblobs.py`

**Problem:** `_select_seed_slots()` (lines 126-144) runs a Python for-loop K times
(K=5 by default), each iteration doing softmax + argmax + scatter on the full
`[B, max_nodes]` logit tensor. Each iteration depends on the previous one (sampling
without replacement), so this is inherently sequential.

**Solution:** Replace with parallel top-K selection:

```python
# Single top-K call replaces the sequential loop
topk_values, topk_indices = torch.topk(logits.masked_fill(~mask, fill_value), k=K, dim=-1)

# Build seed_assign_st via straight-through softmax on each column
soft = F.softmax(logits.unsqueeze(1).expand(-1, K, -1) / tau, dim=-1)  # [B, K, N]
hard = F.one_hot(topk_indices, num_classes=max_nodes).float()  # [B, K, N]
seed_assign_st = hard + (soft - soft.detach())
```

The top-K values are guaranteed unique because `topk` returns distinct indices.
However, the straight-through gradient approximation changes slightly — each soft
distribution sees all nodes rather than masking previously selected ones.
This may need validation that training dynamics are preserved.

**Expected impact:** Eliminates K sequential GPU kernel launches per forward pass.
~20-40% reduction in partitioner time.

---

## Bottleneck #5 (Medium): Per-protein ESM2 disk I/O

**File:** `bioblobs/datasets/featurizers.py`

**Problem:** When using ESM2-based featurizers (`GVPESMFeaturizer`, `GearNetESMFeaturizer`,
`ESM2StaticGraphFeaturizer`), every single protein triggers a separate `torch.load()`
from disk (lines 495, 523, 606):

```python
esm_features = torch.load(cache_path, map_location="cpu", weights_only=False)
```

With ESM2-t30-150M producing 640-dim embeddings per residue, each file is a few KB per
residue. For a dataset of thousands of proteins with `num_workers=16-32`, this creates
massive random I/O pressure — each DataLoader worker issues independent small reads.

Additionally, `weights_only=False` uses full pickle unpickling which is slower than
`weights_only=True` (and less secure).

**Solution:**

1. **Consolidate caches:** Store all ESM2 embeddings in a single memory-mapped file
   (e.g., HDF5 or a single `.pt` archive with an index dict). Sequential reads from
   one large file are dramatically faster than thousands of random small-file reads.

2. **Use `weights_only=True`:** These caches contain plain tensors, not arbitrary
   Python objects. Switching avoids pickle overhead.

3. **Store in float16:** The cache config already supports `cache_dtype: "float16"`.
   Ensure loading casts to float32 only at the last moment. This halves I/O volume.

Implementation sketch for consolidated cache:
```python
# At cache preparation time:
all_embeddings = {}
for protein_name, tensor in protein_embeddings.items():
    all_embeddings[protein_name] = tensor.half()
torch.save(all_embeddings, "esm2_cache_consolidated.pt")

# At training time (one-time load, shared across workers):
cache = torch.load("esm2_cache_consolidated.pt", map_location="cpu", weights_only=True)

# In featurizer:
esm_features = cache[protein["name"]].float()
```

**Expected impact:** 5-10x reduction in data loading I/O time for ESM2 pipelines.
Especially impactful when dataset fits in RAM (memory-mapped access eliminates disk I/O
after first epoch).

---

## Bottleneck #7 (Low): Graph construction in featurizer

**File:** `bioblobs/datasets/featurizers.py`

**Problem:** Every featurizer calls `torch_cluster.knn_graph()` or
`torch_cluster.radius_graph()` per protein during data loading (lines 271-274):

```python
edge_index = torch_cluster.knn_graph(X_ca, k=self.edge_value)
# or
edge_index = torch_cluster.radius_graph(X_ca, r=self.edge_value)
```

For `eps_8` (radius graph with r=8), this is O(N^2) worst case per protein. Since this
runs in DataLoader workers, 16-32 proteins may be building graphs simultaneously,
competing for CPU. The graph topology is purely a function of the 3D coordinates and
the edge construction method — it is identical across epochs.

**Solution:** Cache the computed `edge_index` alongside the protein data on disk. On
subsequent epochs (or runs with the same `edge_types` config), load the cached edge
index instead of recomputing.

Implementation sketch:
```python
def featurize(self, protein):
    cache_key = f"{protein['name']}_{self.edge_method}_{self.edge_value}"
    edge_cache_path = self.cache_dir / f"{cache_key}_edges.pt"

    if edge_cache_path.exists():
        edge_index = torch.load(edge_cache_path, weights_only=True)
    else:
        edge_index = torch_cluster.knn_graph(X_ca, k=self.edge_value)
        torch.save(edge_index, edge_cache_path)
    ...
```

**Expected impact:** After first epoch, graph construction time drops to near-zero.
Most impactful for large proteins (N > 500) where radius_graph is expensive.

---

## How to benchmark

Run the benchmark script before and after each change:

```bash
# Quick smoke test (CPU)
.venv/bin/python test_scripts/bench_bioblobs_pipeline.py --pipeline esm2 --batch-size 8 --warmup 2 --iters 5 --device cpu

# Production-like GPU benchmark
.venv/bin/python test_scripts/bench_bioblobs_pipeline.py --pipeline both --batch-size 128 --warmup 5 --iters 20 --device cuda

# ESM2-only (isolates partitioner + MIL decoder changes)
.venv/bin/python test_scripts/bench_bioblobs_pipeline.py --pipeline esm2 --batch-size 128 --warmup 5 --iters 20 --device cuda

# GearNet-only (includes encoder overhead)
.venv/bin/python test_scripts/bench_bioblobs_pipeline.py --pipeline gearnet --batch-size 128 --warmup 5 --iters 20 --device cuda
```

Compare the per-stage and full_iteration times between runs.
