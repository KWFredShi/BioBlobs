---
name: Louvain Partitioner Implementation
overview: Implement a Louvain partitioner module for BioBlobsFramework that computes and caches graph partitions using the Louvain algorithm. Partitions are precomputed after dataset loading and stored as cluster ID assignments per node, then loaded from cache during framework initialization.
todos:
  - id: create_partitioner_structure
    content: Create partitioners module directory structure with __init__.py and base_partitioner.py
    status: completed
  - id: implement_louvain_partitioner
    content: Implement LouvainPartitioner class with cache management, partition computation, and loading logic
    status: completed
  - id: update_config
    content: Update conf/partitioners/louvian.yaml with hyperparameters (_target_, enabled, seed, resolution)
    status: completed
  - id: update_partitioner_op
    content: Implement PartitionerOp.__call__() to retrieve and apply partitions (simplified for initial testing)
    status: completed
  - id: integrate_framework
    content: Update bioblobs_framework.py to load partitions during partitioner initialization
    status: completed
  - id: create_test_script
    content: Create/update test script to verify partitioner loads successfully with EC dataset in test_mode
    status: completed
isProject: false
---

# Louvain Partitioner Implementation Plan

## Overview

Implement a Louvain partitioner module that:

1. Computes graph partitions using the Louvain community detection algorithm
2. Caches partitions per protein (as list of cluster IDs per node)
3. Loads partitions from cache when available
4. Integrates with BioBlobsFramework pipeline architecture

## Architecture

```mermaid
flowchart TD
    Start[Framework Init] --> CheckPartitioner{Partitioner Enabled?}
    CheckPartitioner -->|No| Skip[Skip Partitioning]
    CheckPartitioner -->|Yes| LoadDataset[Load EC Dataset]
    LoadDataset --> CheckCache{Partition Cache Exists?}
    CheckCache -->|Yes| LoadCache[Load Partitions from Cache]
    CheckCache -->|No| ComputePartitions[Compute Partitions via Louvain]
    ComputePartitions --> SaveCache[Save Partitions to Cache]
    SaveCache --> InitPartitioner[Initialize Partitioner with Partitions]
    LoadCache --> InitPartitioner
    InitPartitioner --> Ready[Framework Ready]
```

## Implementation Steps

### 1. Create Partitioner Module Structure

**Create: `bioblobs/modules/partitioners/__init__.py`**

- Export `BasePartitioner` and `LouvainPartitioner`

**Create: `bioblobs/modules/partitioners/base_partitioner.py`**

- Abstract base class `BasePartitioner(nn.Module)`
- Abstract methods:
  - `load_partitions(dataset, cache_dir)` - Load partitions from cache or compute
  - `get_partition(protein_name)` - Get partition for a specific protein
  - `forward(batch_data, extra)` - Apply partitions to batch (to be implemented in PartitionerOp)

### 2. Implement Louvain Partitioner

**Create: `bioblobs/modules/partitioners/louvain_partitioner.py`**

Key components:

**a) Cache Management:**

- Cache directory: `data/ec_proteinshake/cache/partitions/louvain/`
- Cache file naming: `{split}_{split_name}_{edge_types}_louvain_partitions.pt`
- Cache structure: Dictionary mapping protein name → list of cluster IDs per node
  ```python
  {
      "protein_1": [0, 0, 1, 1, 0, 2, ...],  # cluster_id for each node
      "protein_2": [0, 1, 1, 0, ...],
      ...
  }
  ```


**b) Partition Computation:**

- Method: `_compute_partitions(dataset, cache_file)`
- For each protein in dataset:
  - Extract `edge_index` from graph (from eps graph construction)
  - Convert to NetworkX graph using `torch_geometric.utils.to_networkx`
  - Run Louvain: `nx.community.louvain_communities(g, seed=seed)`
  - Convert communities to cluster ID list per node
  - Store in cache dictionary
- Save cache with `torch.save()`

**c) Partition Loading:**

- Method: `load_partitions(dataset, cache_dir, edge_types, split, split_name)`
- Check if cache file exists
- If exists: load dictionary from cache
- If not: call `_compute_partitions()` then save
- Store partitions in `self.partitions` dictionary

**d) Hyperparameters:**

- `seed` (int): Random seed for Louvain algorithm (default: 123)
- `resolution` (float): Resolution parameter for Louvain (optional, default: 1.0)

### 3. Configuration File

**Update: `conf/partitioners/louvian.yaml`**

```yaml
_target_: bioblobs.modules.partitioners.louvain_partitioner.LouvainPartitioner
enabled: true
seed: 123
resolution: 1.0
```

### 4. Update PartitionerOp

**Update: `bioblobs/modules/pipeline_ops.py`**

Implement `PartitionerOp.__call__()`:

- Extract protein names from `batch_data` (if available via `name` attribute)
- For each protein in batch, retrieve partition from `partitioner.partitions`
- Create assignment matrix or cluster features
- Update `batch_data` with partition information
- Store partition assignments in `extra` dict

**Note:** For initial implementation, focus on loading partitions successfully. The forward pass logic can be simplified to just verify partitions are accessible.

### 5. Framework Integration

**Update: `bioblobs_framework.py`**

In `_build_partitioner()`:

- After instantiating partitioner, if enabled:
  - Get dataset config from framework config
  - Load dataset (or receive dataset as parameter)
  - Call `partitioner.load_partitions(dataset, cache_dir, ...)`
  - Pass necessary parameters: `edge_types`, `split`, `split_name` from dataset config

**Alternative approach:** Pass dataset to partitioner during framework initialization via a separate method call, or make partitioner load partitions lazily on first forward pass.

### 6. Cache Directory Structure

```
data/ec_proteinshake/
├── cache/
│   ├── structure_train_eps_8_0.7_cache.pt  # Existing feature cache
│   └── partitions/                          # NEW
│       └── louvain/
│           ├── structure_train_eps_8_louvain_partitions.pt
│           ├── structure_val_eps_8_louvain_partitions.pt
│           └── structure_test_eps_8_louvain_partitions.pt
```

### 7. Testing Script

**Create/Update: Test script to verify partitioner loading**

Test flow:

1. Initialize EC dataset with `test_mode=True` (10 samples per split)
2. Initialize BioBlobsFramework with partitioner enabled
3. Verify partitions are loaded/computed successfully
4. Print sample partition assignments to verify format
5. Verify partitions are lists of cluster IDs per node

**Key assertions:**

- Partitions dictionary is populated
- Each partition is a list of integers (cluster IDs)
- Partition length matches number of nodes in corresponding protein
- Cache files are created in correct location

## Files to Create/Modify

1. **Create:**

   - `bioblobs/modules/partitioners/__init__.py`
   - `bioblobs/modules/partitioners/base_partitioner.py`
   - `bioblobs/modules/partitioners/louvain_partitioner.py`

2. **Update:**

   - `conf/partitioners/louvian.yaml` (currently empty)
   - `bioblobs/modules/pipeline_ops.py` (implement PartitionerOp.**call**)
   - `bioblobs_framework.py` (integrate partitioner loading)

3. **Test:**

   - Create test script or update `test_modular_framework.py` to test partitioner loading

## Dependencies

- `networkx` (for Louvain algorithm)
- `torch_geometric.utils.to_networkx` (for graph conversion)
- Existing dataset loading infrastructure

## Key Design Decisions

1. **Cache Location:** Store partitions in `data/ec_proteinshake/cache/partitions/louvain/` to separate from feature cache
2. **Cache Key:** Include `edge_types` in cache filename since partitions depend on graph structure
3. **Partition Format:** List of cluster IDs per node (e.g., `[0, 0, 1, 1, 0]`) for easy indexing
4. **Computation Timing:** Compute partitions after dataset loading, during framework initialization when partitioner is enabled
5. **Lazy Loading:** Partitions loaded per-split when partitioner is initialized, not on-demand during forward pass

## Testing Checklist

- [ ] Partitioner module can be instantiated via Hydra config
- [ ] Partitions are computed correctly for test dataset (10 proteins)
- [ ] Cache files are created in correct location
- [ ] Partitions are loaded from cache on second run
- [ ] Partition format is correct (list of cluster IDs per node)
- [ ] Framework initializes successfully with partitioner enabled
- [ ] Partitions are accessible via `partitioner.get_partition(protein_name)`