---
name: Single-file Cache per Split
overview: Implement single-file disk cache for pre-computed protein features in EC dataset to eliminate redundant feature computation across epochs, reducing training time by 5-10x after initial cache build.
todos:
  - id: modify_load_function
    content: Add cache check and load logic to load_from_pdb_csv_structure()
    status: completed
  - id: create_precompute
    content: Create _precompute_and_cache_features() function
    status: completed
  - id: update_init
    content: Update ProteinClassificationDataset.__init__() to handle cached data
    status: completed
  - id: modify_getitem
    content: Modify __getitem__() to return cached data directly
    status: in_progress
  - id: test_cache
    content: Run test_preprocessing.py to verify cache creation and loading
    status: pending
---

# Single-File Cache Implementation Plan

## Overview

Add disk-based caching to store pre-computed protein features (node_s, node_v, edge_s, edge_v) for each split. After the first run computes and caches features, subsequent runs will load instantly from disk.

## Architecture

```mermaid
flowchart TD
    Start[get_dataset called] --> CheckCache{Cache file exists?}
    CheckCache -->|Yes| LoadCache[Load .pt file from disk]
    CheckCache -->|No| ComputeFeatures[Compute features for all proteins]
    ComputeFeatures --> SaveCache[Save to .pt file]
    SaveCache --> CreateDataset[Create ProteinClassificationDataset]
    LoadCache --> CreateDataset
    CreateDataset --> Return[Return train/val/test datasets]
```

## Cache Structure

```
data/ec_proteinshake/
├── pdb/
├── structure/
├── labels.csv
└── cache/                          # NEW
    ├── structure_train_knn30.pt    # Cached train features
    ├── structure_val_knn30.pt      # Cached val features
    └── structure_test_knn30.pt     # Cached test features
```

## Implementation Steps

### 1. Modify `load_from_pdb_csv_structure()` in [`utils/proteinshake_dataset.py`](utils/proteinshake_dataset.py)

**Location:** Lines 430-554

**Changes:**

- Add cache directory setup after line 469
- For each split, check if cache exists before loading PDBs
- If cache exists: load pre-computed features directly
- If not: compute features after loading structures, then save cache

**Key additions:**

```python
# After line 471 (after base_path setup)
cache_dir = base_path / "cache"
cache_dir.mkdir(exist_ok=True)

# For each split, before loading structures (around line 482)
cache_file = cache_dir / f"{split}_{split_name}_{edge_types}.pt"
if cache_file.exists():
    print(f"Loading {split_name} from cache: {cache_file}")
    cached_data = torch.load(cache_file)
    structures[split_name] = cached_data
    continue  # Skip PDB loading
```

### 2. Add Feature Pre-computation Function

**New function in [`utils/proteinshake_dataset.py`](utils/proteinshake_dataset.py):**

Create `_precompute_and_cache_features()` after line 554:

- Takes list of structure dicts + dataset parameters
- Creates temporary ProteinClassificationDataset
- Iterates through all samples with tqdm progress bar
- Calls `_featurize_as_graph()` for each structure
- Returns list of PyTorch Geometric Data objects
- Saves to cache file with `torch.save()`

**Purpose:** Centralize the featurization logic with progress tracking

### 3. Update `ProteinClassificationDataset.__init__()`

**Location:** Lines 70-114 in [`utils/proteinshake_dataset.py`](utils/proteinshake_dataset.py)

**Changes:**

- Add flag to detect if data_list contains raw structures or cached Data objects
- If cached Data objects: store directly, skip featurization in `__getitem__`
- If raw structures: use existing on-the-fly featurization

**Check at line 81:**

```python
self.data_list = data_list
self.is_cached = isinstance(data_list[0], torch_geometric.data.Data) if data_list else False
```

### 4. Modify `__getitem__()` Method

**Location:** Lines 150-151 in [`utils/proteinshake_dataset.py`](utils/proteinshake_dataset.py)

**Changes:**

```python
def __getitem__(self, i):
    if self.is_cached:
        return self.data_list[i]  # Already featurized
    return self._featurize_as_graph(self.data_list[i])  # Compute on-the-fly
```

### 5. Add Cache Information to Test Script

**Location:** [`test_preprocessing.py`](test_preprocessing.py) lines 28-39

**Optional enhancement:**

- Add printout showing whether cache was used or created
- Show cache file sizes and locations
- Helps users understand caching behavior

## Cache Invalidation (Manual)

Users must manually delete cache files when:

- Changing `edge_types` (e.g., knn_30 → knn_8)
- Changing `num_rbf` or `num_positional_embeddings`
- Updating preprocessing logic

**Command to rebuild:**

```bash
rm -rf data/ec_proteinshake/cache/
```

## Expected Performance

| Phase | Time (10k proteins) | Memory Usage |

|-------|---------------------|--------------|

| First run (build cache) | ~15-30 min | ~50-100 GB |

| Load from cache | ~5-10 sec | ~50-100 GB |

| Training epoch | No overhead | Batch only |

## Files to Modify

1. [`utils/proteinshake_dataset.py`](utils/proteinshake_dataset.py) - Main implementation
2. [`test_preprocessing.py`](test_preprocessing.py) - Optional: Add cache status info

## Testing

After implementation, verify:

1. First run builds cache with progress bar
2. Second run loads instantly (< 10 sec)
3. Features match original implementation (compare sample outputs)
4. DataLoader works with cached data
5. Cache files created in correct location