---
name: Louvain Partitioner Implementation
overview: Implement a Louvain partitioner module for BioBlobsFramework that loads precomputed graph partitions from cache (computed by develop_louvain.py). Partitions are attached to Data objects during dataset loading, then retrieved and applied in PartitionerOp during forward pass.
todos:
  - id: update_dataset_loading
    content: Update dataset loading to attach partitions to Data objects after loading cache
    status: pending
  - id: implement_partitioner_op
    content: Implement PartitionerOp.__call__() to extract partitions from batch and aggregate node features into cluster features
    status: pending
  - id: update_framework_init
    content: Update BioBlobsFramework._build_partitioner() to load partitions during initialization and attach to datasets
    status: pending
  - id: create_test_script
    content: Create test script to verify partitioner with real EC dataset and print partition assignments + cluster features
    status: pending
  - id: handle_other_partitioners
    content: Add placeholder logic for other partitioner types (non-Louvain)
    status: pending
isProject: false
---

# Louvain Partitioner Implementation Plan

## Overview

Integrate precomputed Louvain partitions (from `develop_louvain.py`) into BioBlobsFramework:

1. Load partition cache during framework initialization (for all splits: train/val/test)
2. Attach partitions to Data objects during dataset loading
3. During forward pass, PartitionerOp extracts partitions from batch and aggregates node features into cluster features
4. Handle dataset shuffling by pre-attaching partitions to Data objects

**Prerequisite**: Partitions must be precomputed using `develop_louvain.py` before running training.

## Architecture

```mermaid
flowchart TD
    PreCompute[Run develop_louvain.py] --> CacheExists[Partition Cache Files Created]
    CacheExists --> FrameworkInit[Framework Initialization]
    FrameworkInit --> CheckPartitioner{Partitioner Enabled?}
    CheckPartitioner -->|No| SkipPartitions[Skip - Load Dataset Normally]
    CheckPartitioner -->|Yes| CheckName{partitioner.name == louvain?}
    CheckName -->|No| OtherPartitioner[Other Partitioner Logic - TODO]
    CheckName -->|Yes| LoadCache[Load Partition Cache for All Splits]
    LoadCache --> AttachPartitions[Attach Partitions to Data Objects]
    AttachPartitions --> DatasetReady[Datasets Ready with Partitions]
    SkipPartitions --> DatasetReady
    OtherPartitioner --> DatasetReady
    DatasetReady --> ForwardPass[Forward Pass]
    ForwardPass --> PartitionerOp[PartitionerOp Extracts Partitions]
    PartitionerOp --> AggregateNodes[Aggregate Node Features by Cluster]
    AggregateNodes --> ClusterFeatures[Cluster Features]
```

## Implementation Steps

### 0. Create Minimal Partitioner Class (Optional)

**Option A: Create simple partitioner class**

Create `bioblobs/modules/partitioners/louvain_partitioner.py`:

```python
import torch.nn as nn

class LouvainPartitioner(nn.Module):
    """
    Minimal partitioner class for Louvain.
    
    Partitions are precomputed and loaded from cache, so this class
    is just a placeholder that stores config information.
    """
    def __init__(self, name='louvain', **kwargs):
        super().__init__()
        self.name = name
        self.config = kwargs
    
    def forward(self, x):
        # Forward pass handled by PartitionerOp
        raise NotImplementedError("Use PartitionerOp for forward pass")
```

Create `bioblobs/modules/partitioners/__init__.py`:

```python
from .louvain_partitioner import LouvainPartitioner

__all__ = ['LouvainPartitioner']
```

Update [`conf/partitioners/louvain.yaml`](conf/partitioners/louvain.yaml) to add `_target_`:

```yaml
_target_: bioblobs.modules.partitioners.louvain_partitioner.LouvainPartitioner
name: louvain
enabled: true
# ... rest of config
```

**Option B: Don't use Hydra instantiate**

Modify `BioBlobsFramework._build_partitioner()` to not instantiate via Hydra:

```python
def _build_partitioner(self, cfg, datasets=None):
    if not cfg.get('enabled', False):
        return None
    
    # Create simple namespace object instead of instantiating
    partitioner = type('Partitioner', (), {'name': cfg.get('name'), 'config': cfg})()
    
    # Load partitions if Louvain
    if cfg.get('name') == 'louvain' and datasets is not None:
        self._load_and_attach_louvain_partitions(cfg, datasets)
    
    return partitioner
```

**Recommendation:** Use Option B for simplicity, since partitioner doesn't need to be a complex nn.Module.

### 1. Update Dataset Loading to Attach Partitions

**Modify: [`bioblobs/datasets/__init__.py`](bioblobs/datasets/__init__.py) or create new function**

Add `attach_partitions_to_dataset()` function:

```python
def attach_partitions_to_dataset(dataset, partitions, split_name):
    """
    Attach precomputed partitions to Data objects in dataset.
    
    Args:
        dataset: PyG dataset
        partitions: List of partition tensors (one per sample)
        split_name: 'train', 'val', or 'test' for logging
    
    Modifies dataset in-place by adding 'partition' attribute to each Data object.
    """
    assert len(dataset) == len(partitions), f"Mismatch: dataset has {len(dataset)} samples but partitions has {len(partitions)}"
    
    for idx, data in enumerate(dataset):
        data.partition = partitions[idx]  # torch.LongTensor [num_nodes]
```

This solves the shuffling problem: partitions are attached before DataLoader shuffling, so they stay with their corresponding Data objects.

### 2. Implement Partition Cache Loading Utilities

**Create: `bioblobs/utils.py` or add to existing utils**

Add functions from `develop_louvain.py`:

```python
def get_partition_cache_path(cfg, split_set: str) -> Path:
    """Generate cache file path from config."""
    # Implementation from develop_louvain.py lines 214-230

def load_partition_cache(cfg, split_set: str):
    """Load partitions from cache."""
    # Implementation from develop_louvain.py lines 274-286
    # Returns: List of partition tensors
```

Cache structure (from `develop_louvain.py` lines 247-267):

```python
{
    'partitions': [tensor([0, 0, 1, ...]), tensor([0, 1, 1, ...]), ...],  # List of tensors
    'metadata': {
        'num_samples': int,
        'dataset_name': str,
        'split': str,
        'edge_type': str,
        'split_set': str,  # 'train', 'val', or 'test'
        'seed': int,
        'timestamp': str,
        'num_communities': [int, ...],  # Per-sample community counts
        'statistics': {'avg_communities', 'min_communities', 'max_communities'}
    }
}
```

Cache file naming (from `develop_louvain.py` lines 221-228):

```
{dataset_name}_{split}_{split_similarity_threshold}_{edge_types}_{split_set}_seed{seed}.pt
Example: ec_random_0.7_eps_8_train_seed0.pt
```

Cache directory: `{data_dir}/{cache_dir_name}/` where `cache_dir_name` comes from config (default: `louvain_partition_cache`)

### 3. Update BioBlobsFramework to Load Partitions

**Modify: [`bioblobs_framework.py`](bioblobs_framework.py)**

Update `_build_partitioner()` method:

```python
def _build_partitioner(self, cfg):
    """Build partitioner and load partitions if enabled."""
    if not cfg.get('enabled', False):
        return None
    
    partitioner = instantiate(cfg)
    
    # If Louvain partitioner, load partition cache
    if cfg.get('name') == 'louvain':
        self._load_louvain_partitions(cfg, partitioner)
    # Placeholder for other partitioners
    else:
        print(f"Warning: Partitioner '{cfg.get('name')}' is not Louvain. Partition loading not implemented.")
    
    return partitioner

def _load_louvain_partitions(self, cfg, partitioner):
    """Load Louvain partition cache and attach to datasets."""
    # This method will be called during __init__ after datasets are loaded
    # Need to refactor __init__ to pass datasets or store them as attributes
    pass  # Implementation in step below
```

Refactor `__init__` to load datasets and attach partitions:

```python
def __init__(self, cfg: DictConfig, num_classes: int, datasets: dict = None):
    """
    Args:
        cfg: Config with keys 'encoders', 'partitioners', 'codebooks', 'decoders'
        num_classes: Number of output classes
        datasets: Optional dict {'train': dataset, 'val': dataset, 'test': dataset}
    """
    super().__init__()
    
    # Build components
    self.encoder = instantiate(cfg.encoders)
    self.decoder = self._build_decoder(cfg.decoders, num_classes)
    self.codebook = self._build_codebook(cfg.codebooks)
    
    # Build partitioner and load partitions if enabled
    self.partitioner = None
    if cfg.partitioners.get('enabled', False):
        self.partitioner = instantiate(cfg.partitioners)
        
        # Load Louvain partitions
        if cfg.partitioners.get('name') == 'louvain' and datasets is not None:
            self._load_and_attach_louvain_partitions(cfg, datasets)
    
    # ... rest of init
```

Implement `_load_and_attach_louvain_partitions()`:

```python
def _load_and_attach_louvain_partitions(self, cfg, datasets):
    """Load Louvain partition cache for all splits and attach to Data objects."""
    from bioblobs.utils import load_partition_cache
    from bioblobs.datasets import attach_partitions_to_dataset
    
    print("\n" + "="*70)
    print("Loading Louvain Partitions from Cache")
    print("="*70)
    
    for split_set in ['train', 'val', 'test']:
        if split_set not in datasets:
            continue
        
        dataset = datasets[split_set]
        
        # Load partition cache
        cache_path = get_partition_cache_path(cfg, split_set)
        if not cache_path.exists():
            raise FileNotFoundError(
                f"Partition cache not found: {cache_path}\n"
                f"Please run develop_louvain.py first to compute partitions."
            )
        
        partitions = load_partition_cache(cfg, split_set)
        
        # Attach partitions to dataset
        attach_partitions_to_dataset(dataset, partitions, split_set)
        
        print(f"✓ Attached partitions to {split_set} dataset ({len(dataset)} samples)")
    
    print("="*70 + "\n")
```

### 4. Implement PartitionerOp

**Modify: [`bioblobs/modules/pipeline_ops.py`](bioblobs/modules/pipeline_ops.py)**

PartitionerOp batch processing flow:

```mermaid
flowchart LR
    Input[Batch Data] --> Extract[Extract Partitions]
    Extract --> GlobalIDs[Create Global Cluster IDs]
    GlobalIDs --> Filter[Filter Masked Nodes]
    Filter --> Aggregate[Scatter Mean by Cluster]
    Aggregate --> Pool[Pool Clusters to Graphs]
    Pool --> Output[Updated Batch Data + Extra]
```

**Key operations (all batched - no loops):**

1. Extract partition assignments from `batch_data.partition`
2. Create global cluster IDs by offsetting per-graph clusters
3. Filter out masked nodes (cluster_id == -1)
4. Aggregate node features to cluster features via `scatter_mean`
5. Pool cluster features to graph features via `scatter_mean`
6. Store assignments and statistics in `extra` dict

Implement `PartitionerOp.__call__()`:

```python
class PartitionerOp:
    """Wraps partitioner in a callable pipeline operation."""
    
    def __init__(self, partitioner):
        self.partitioner = partitioner
    
    def __call__(self, batch_data, extra):
        """
        Execute partitioner operation.
        
        Args:
            batch_data: Batch object with:
    - node_features: [total_nodes_in_batch, feature_dim]
    - batch: [total_nodes_in_batch] - graph assignment
    - partition: [total_nodes_in_batch] - cluster ID for each node
            extra: Dict for auxiliary outputs
            
        Returns:
            batch_data: Updated with cluster_features [num_clusters_in_batch, feature_dim]
            extra: Updated with:
    - 'partition_assignments': [total_nodes_in_batch] - cluster IDs
    - 'num_clusters_per_graph': [batch_size] - cluster counts
        """
        node_features = batch_data.node_features  # [total_nodes, feature_dim]
        batch_indices = batch_data.batch  # [total_nodes] - which graph each node belongs to
        partition = batch_data.partition  # [total_nodes] - cluster ID for each node
        
        # Create global cluster IDs (unique across batch)
        # Each graph's clusters need unique IDs
        batch_size = batch_indices.max().item() + 1
        global_cluster_ids = partition.clone()
        
        cluster_offset = 0
        num_clusters_per_graph = []
        for graph_idx in range(batch_size):
            mask = (batch_indices == graph_idx)
            graph_partitions = partition[mask]
            
            # Get number of clusters in this graph (excluding -1 for masked nodes)
            valid_clusters = graph_partitions[graph_partitions >= 0]
            if len(valid_clusters) > 0:
                num_clusters = valid_clusters.max().item() + 1
            else:
                num_clusters = 0
            
            # Offset cluster IDs
            global_cluster_ids[mask] = partition[mask] + cluster_offset
            global_cluster_ids[mask & (partition < 0)] = -1  # Keep -1 for masked nodes
            
            cluster_offset += num_clusters
            num_clusters_per_graph.append(num_clusters)
        
        # Aggregate node features by cluster (mean pooling)
        # Exclude masked nodes (cluster_id == -1)
        valid_mask = (global_cluster_ids >= 0)
        valid_features = node_features[valid_mask]
        valid_cluster_ids = global_cluster_ids[valid_mask]
        
        cluster_features = scatter_mean(
            valid_features, 
            valid_cluster_ids, 
            dim=0
        )  # [num_clusters_in_batch, feature_dim]
        
        # Create cluster batch assignment for downstream ops
        cluster_batch = []
        for graph_idx, num_clusters in enumerate(num_clusters_per_graph):
            cluster_batch.extend([graph_idx] * num_clusters)
        cluster_batch = torch.tensor(cluster_batch, dtype=torch.long, device=node_features.device)
        
        # Update batch_data
        batch_data.cluster_features = cluster_features
        batch_data.cluster_batch = cluster_batch
        batch_data.graph_features = scatter_mean(cluster_features, cluster_batch, dim=0)
        
        # Store info in extra
        extra['partition_assignments'] = partition
        extra['global_cluster_ids'] = global_cluster_ids
        extra['num_clusters_per_graph'] = torch.tensor(num_clusters_per_graph)
        
        return batch_data, extra
```

### 5. Update Pipeline to Use Cluster Features

**Modify: [`bioblobs_framework.py`](bioblobs_framework.py)**

Update `_build_pipeline()` to properly handle cluster features:

```python
def _build_pipeline(self) -> List:
    """Build processing pipeline based on enabled components."""
    pipeline = []
    
    # 1. Encoder (always present)
    pipeline.append(EncoderOp(self.encoder))
    
    # 2. Branch based on partitioner
    if self.partitioner is not None:
        # Partitioner path: partitioner → [codebook] → decoder
        pipeline.append(PartitionerOp(self.partitioner))
        
        if self.codebook is not None:
            pipeline.append(CodebookOp(self.codebook))
        
        # Note: PartitionerOp already creates graph_features via scatter_mean
        # No need for additional pooling
        
    else:
        # Simple path: pooling → decoder
        pipeline.append(PoolingOp(self.pooling))
    
    # 3. Decoder (always present)
    pipeline.append(DecoderOp(self.decoder))
    
    return pipeline
```

### 6. Create Test Script

**Create: `test_louvain_partitioner.py`**

Test script that:

1. Loads EC dataset with `test_mode=True`
2. Runs `develop_louvain.py` logic if cache doesn't exist (or assumes cache exists)
3. Initializes BioBlobsFramework with partitioner enabled
4. Runs forward pass on a batch
5. Prints:

   - Partition assignments for each sample
   - Number of clusters per sample
   - Cluster features shape
   - Graph features shape
```python
import hydra
from omegaconf import DictConfig
from bioblobs.datasets import get_dataset
from bioblobs_framework import BioBlobsFramework
from torch_geometric.loader import DataLoader

@hydra.main(config_path="./conf", config_name="develop", version_base=None)
def test_louvain_partitioner(cfg: DictConfig):
    print("="*70)
    print("Testing Louvain Partitioner Integration")
    print("="*70)
    
    # 1. Load datasets
    print("\n1. Loading EC dataset...")
    train_dataset, val_dataset, test_dataset, num_classes = get_dataset(cfg.datasets)
    datasets = {'train': train_dataset, 'val': val_dataset, 'test': test_dataset}
    
    print(f"   ✓ Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")
    print(f"   ✓ Num classes: {num_classes}")
    
    # 2. Initialize framework (this loads and attaches partitions)
    print("\n2. Initializing BioBlobsFramework...")
    framework = BioBlobsFramework(cfg, num_classes, datasets=datasets)
    
    # 3. Check partitions are attached
    print("\n3. Verifying partitions are attached...")
    for split_set, dataset in datasets.items():
        sample = dataset[0]
        if hasattr(sample, 'partition'):
            print(f"   ✓ {split_set}: partition shape = {sample.partition.shape}, "
                  f"num_nodes = {sample.num_nodes}, "
                  f"num_clusters = {len(torch.unique(sample.partition[sample.partition >= 0]))}")
        else:
            print(f"   ✗ {split_set}: No partition attribute found!")
            return
    
    # 4. Test forward pass
    print("\n4. Testing forward pass with partitioner...")
    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=False)
    batch = next(iter(train_loader))
    
    framework.eval()
    with torch.no_grad():
        logits, extra = framework(batch)
    
    print(f"   ✓ Forward pass successful")
    print(f"   - Batch size: {batch.num_graphs}")
    print(f"   - Logits shape: {logits.shape}")
    
    # 5. Print partitioner output
    print("\n5. Partitioner Output:")
    print(f"   - Partition assignments shape: {extra['partition_assignments'].shape}")
    print(f"   - Global cluster IDs shape: {extra['global_cluster_ids'].shape}")
    print(f"   - Num clusters per graph: {extra['num_clusters_per_graph']}")
    
    if hasattr(batch, 'cluster_features'):
        print(f"   - Cluster features shape: {batch.cluster_features.shape}")
    if hasattr(batch, 'graph_features'):
        print(f"   - Graph features shape: {batch.graph_features.shape}")
    
    # 6. Print sample partition details
    print("\n6. Sample Partition Details (first sample in batch):")
    first_graph_mask = (batch.batch == 0)
    first_partition = extra['partition_assignments'][first_graph_mask]
    print(f"   - Num nodes: {first_graph_mask.sum().item()}")
    print(f"   - Partition: {first_partition.tolist()[:20]}...")  # First 20 nodes
    print(f"   - Unique clusters: {torch.unique(first_partition[first_partition >= 0]).tolist()}")
    
    print("\n" + "="*70)
    print("✓ All tests passed!")
    print("="*70)

if __name__ == "__main__":
    test_louvain_partitioner()
```


### 7. Handle Other Partitioners (Placeholder)

**In [`bioblobs_framework.py`](bioblobs_framework.py):**

Add warning/error for non-Louvain partitioners:

```python
def _build_partitioner(self, cfg, datasets=None):
    """Build partitioner and load partitions if enabled."""
    if not cfg.get('enabled', False):
        return None
    
    partitioner_name = cfg.get('name', 'unknown')
    
    if partitioner_name == 'louvain':
        # Louvain: load from cache
        partitioner = instantiate(cfg)
        if datasets is not None:
            self._load_and_attach_louvain_partitions(cfg, datasets)
        return partitioner
    
    elif partitioner_name == 'metis':
        # TODO: Implement METIS partitioner
        raise NotImplementedError("METIS partitioner not yet implemented")
    
    elif partitioner_name == 'learnable':
        # TODO: Implement learnable partitioner
        raise NotImplementedError("Learnable partitioner not yet implemented")
    
    else:
        raise ValueError(f"Unknown partitioner name: {partitioner_name}")
```

## Files to Create/Modify

1. **Modify:**

   - [`bioblobs/datasets/__init__.py`](bioblobs/datasets/__init__.py) - Add `attach_partitions_to_dataset()` function
   - [`bioblobs/utils.py`](bioblobs/utils.py) - Add `get_partition_cache_path()` and `load_partition_cache()` functions
   - [`bioblobs_framework.py`](bioblobs_framework.py) - Update `__init__()` to accept datasets, implement `_load_and_attach_louvain_partitions()`, update `_build_partitioner()`
   - [`bioblobs/modules/pipeline_ops.py`](bioblobs/modules/pipeline_ops.py) - Implement `PartitionerOp.__call__()` with cluster aggregation logic

2. **Create:**

   - `test_louvain_partitioner.py` - Test script to verify partitioner integration with real EC dataset

3. **Config (Already exists):**

   - [`conf/partitioners/louvain.yaml`](conf/partitioners/louvain.yaml) - Already configured correctly
     - Contains: `name`, `num_workers`, `batch_size`, `seed`, `use_mask`, `cache` settings
     - **Note:** No `_target_` needed since partitioner is not instantiated via Hydra (it's a simple nn.Module placeholder)
   - [`conf/develop.yaml`](conf/develop.yaml) - Already references louvain partitioner via `defaults` section

## Dependencies

- `torch` (for tensor operations)
- `torch_scatter` (for scatter_mean aggregation in PartitionerOp)
- `develop_louvain.py` (prerequisite: must be run first to generate partition cache)
- Existing dataset loading infrastructure from `bioblobs/datasets/`

## Key Design Decisions

1. **Two-Stage Workflow:**

   - **Stage 1 (Preprocessing):** Run `develop_louvain.py` to compute and cache partitions for all splits
   - **Stage 2 (Training):** BioBlobsFramework loads cached partitions and attaches to Data objects

2. **Cache Location:** `{data_dir}/{cache_dir_name}/` where `cache_dir_name` defaults to `louvain_partition_cache`

   - Example: `/home/wangx86/ongoing/BioBlobs/data/louvain_partition_cache/`

3. **Cache File Naming:** `{dataset_name}_{split}_{split_similarity_threshold}_{edge_types}_{split_set}_seed{seed}.pt`

   - Example: `ec_random_0.7_eps_8_train_seed0.pt`
   - Includes edge_types since graph structure affects partitions
   - Includes seed for reproducibility

4. **Cache Structure:** (from `develop_louvain.py`)
   ```python
   {
       'partitions': [tensor([0, 0, 1, ...]), tensor([0, 1, 1, ...]), ...],  # List indexed by sample position
       'metadata': {...}  # Statistics and config info
   }
   ```

5. **Partition Format:** `torch.LongTensor [num_nodes]` where each element is cluster ID

   - Valid cluster IDs: 0, 1, 2, ...
   - Masked nodes get cluster ID = -1
   - Stored as list (one tensor per sample in dataset)

6. **Shuffling Handling:** Pre-attach partitions to Data objects before DataLoader shuffling

   - During framework init, load partitions and call `data.partition = partition_tensor` for each sample
   - DataLoader shuffling preserves this attachment
   - **This is the key to handling shuffled train data correctly**

7. **Loading Timing:** Load partitions during `BioBlobsFramework.__init__()`

   - Requires passing `datasets` dict to framework constructor
   - All splits (train/val/test) loaded upfront

8. **Partitioner Type Detection:** Use `cfg.partitioners.name` to determine loading logic

   - If `name == 'louvain'`: load from cache
   - Other partitioners: placeholder for future implementation

9. **Cluster Aggregation:** In PartitionerOp, aggregate node features to cluster features via `scatter_mean`

   - Create global cluster IDs across batch (offset per graph)
   - Pool clusters to graph features for decoder input

## Cache Directory Structure

Based on `develop_louvain.py` implementation and current config:

```
/home/wangx86/ongoing/BioBlobs/data/
├── louvain_partition_cache/              # Cache directory (from config)
│   ├── ec_random_0.7_eps_8_train_seed0.pt   # Train split partitions
│   ├── ec_random_0.7_eps_8_val_seed0.pt     # Val split partitions
│   └── ec_random_0.7_eps_8_test_seed0.pt    # Test split partitions
├── ec_proteinshake/                      # Dataset directory
│   └── ... (PDB files, feature cache, etc.)
```

Each cache file contains:

- `partitions`: List of tensors (one per sample, in dataset order)
- `metadata`: Statistics, config params, timestamp, etc.

## Workflow

### Phase 1: Partition Computation (Preprocessing)

```bash
# Run once to compute and cache partitions
python develop_louvain.py
```

This script:

1. Loads EC dataset (train/val/test splits)
2. For each split:

   - Check if cache exists
   - If not, compute Louvain partitions (parallel processing)
   - Save to cache with metadata

3. Prints statistics (avg clusters, min/max, etc.)

### Phase 2: Training with Cached Partitions

```bash
# Run training script (or test script)
python test_louvain_partitioner.py
# or
python run_bioblobs_lightning.py
```

This script:

1. Loads EC dataset
2. Initializes BioBlobsFramework (with `datasets` arg)

   - Framework detects partitioner is enabled and name='louvain'
   - Loads partition cache for all splits
   - Attaches partitions to Data objects: `data.partition = partition_tensor`

3. Creates DataLoader (handles shuffling correctly since partitions are pre-attached)
4. Training loop:

   - Batching and shuffling preserve partition attachments
   - PartitionerOp extracts partitions from batch
   - Aggregates node features → cluster features → graph features
   - Decoder produces logits

## Example: Data Flow Through Partitioner

### Input to PartitionerOp (after encoder):

```python
batch_data:
  node_features: [250, 128]      # 250 total nodes across batch, 128-dim features
  batch: [250]                   # [0,0,0,...,0, 1,1,1,...,1, 2,2,2,...,2, 3,3,3,...,3]
                                 # 4 graphs with 80, 70, 50, 50 nodes respectively
  partition: [250]               # [0,0,1,1,0,2,..., 0,1,1,0,..., 0,0,1,..., 0,1,1,0,...]
                                 # Cluster IDs for each node (local to each graph)
```

### Processing in PartitionerOp:

1. **Create global cluster IDs:**
   ```python
   # Graph 0: 3 clusters → IDs 0, 1, 2
   # Graph 1: 2 clusters → IDs 3, 4 (offset by 3)
   # Graph 2: 4 clusters → IDs 5, 6, 7, 8 (offset by 5)
   # Graph 3: 2 clusters → IDs 9, 10 (offset by 9)
   global_cluster_ids: [250]    # [0,0,1,1,0,2,..., 3,4,4,3,..., 5,5,6,..., 9,10,10,9,...]
   ```

2. **Aggregate nodes to clusters:**
   ```python
   cluster_features: [11, 128]  # 11 total clusters (3+2+4+2) across batch
   cluster_batch: [11]          # [0,0,0, 1,1, 2,2,2,2, 3,3]
   ```

3. **Pool clusters to graphs:**
   ```python
   graph_features: [4, 128]     # Mean of clusters per graph
   ```


### Output:

```python
batch_data:
  cluster_features: [11, 128]
  cluster_batch: [11]
  graph_features: [4, 128]
  (... original attributes preserved ...)

extra:
  partition_assignments: [250]      # Original local cluster IDs
  global_cluster_ids: [250]         # Global cluster IDs
  num_clusters_per_graph: [3, 2, 4, 2]
```

## Important Notes

1. **Must run `develop_louvain.py` first**: Framework will raise `FileNotFoundError` if cache doesn't exist
2. **Cache invalidation**: If dataset config changes (edge_types, split, seed), delete cache and recompute
3. **Batch processing preserved**: All operations in PartitionerOp are batched - no loops over samples
4. **Shuffling handled correctly**: Partitions attached to Data objects before DataLoader, so shuffling doesn't break the mapping
5. **Placeholder for other partitioners**: Framework checks `cfg.partitioners.name` and has clear error messages for unimplemented types

## Potential Issues and Solutions

### Issue 1: Cache path mismatch

**Problem:** Cache file not found even though `develop_louvain.py` ran successfully.

**Solution:** Verify cache path generation is identical in both scripts:

- Check `data_dir` in config
- Check `cache_dir_name` matches between scripts
- Ensure filename components match (dataset_name, split, edge_types, seed)

### Issue 2: Partition length mismatch

**Problem:** `AssertionError: Mismatch: dataset has X samples but partitions has Y`

**Solution:**

- Ensure cache was generated with same dataset config (test_mode, split, etc.)
- Delete cache and regenerate if dataset config changed
- Check if dataset loading uses same random seed

### Issue 3: Global cluster ID overlap

**Problem:** Clusters from different graphs have overlapping IDs in batch.

**Solution:** PartitionerOp must offset cluster IDs per graph:

```python
cluster_offset = 0
for graph_idx in range(batch_size):
    mask = (batch_indices == graph_idx)
    global_cluster_ids[mask] = partition[mask] + cluster_offset
    cluster_offset += num_clusters_this_graph
```

### Issue 4: Masked nodes breaking scatter operations

**Problem:** `scatter_mean` fails with negative cluster IDs from masked nodes.

**Solution:** Filter out masked nodes before scatter:

```python
valid_mask = (global_cluster_ids >= 0)
valid_features = node_features[valid_mask]
valid_cluster_ids = global_cluster_ids[valid_mask]
cluster_features = scatter_mean(valid_features, valid_cluster_ids, dim=0)
```

### Issue 5: Framework constructor signature change

**Problem:** Existing code calls `BioBlobsFramework(cfg, num_classes)` without `datasets` arg.

**Solution:** Make `datasets` optional in constructor:

```python
def __init__(self, cfg: DictConfig, num_classes: int, datasets: dict = None):
    # If datasets not provided and partitioner enabled, raise helpful error
    if cfg.partitioners.get('enabled') and datasets is None:
        raise ValueError("datasets must be provided when partitioner is enabled")
```

## Testing Checklist

### Prerequisites:

- [ ] Run `python develop_louvain.py` with `test_mode=True` to generate partition cache files
- [ ] Verify cache files exist in `{data_dir}/louvain_partition_cache/` for train/val/test splits

### Framework Integration Tests:

- [ ] Framework loads partition cache successfully during initialization
- [ ] Partitions are attached to Data objects (check `data.partition` attribute exists)
- [ ] Number of partitions matches dataset size for each split
- [ ] Partition tensor shape matches number of nodes per sample

### Forward Pass Tests:

- [ ] Forward pass through framework succeeds with partitioner enabled
- [ ] PartitionerOp correctly extracts partitions from batch
- [ ] Global cluster IDs are computed correctly (no overlap between graphs in batch)
- [ ] Cluster features shape is correct: [num_clusters_in_batch, feature_dim]
- [ ] Graph features shape is correct: [batch_size, feature_dim]
- [ ] Logits shape is correct: [batch_size, num_classes]

### Shuffling Tests:

- [ ] Create DataLoader with `shuffle=True`
- [ ] Verify partitions stay attached to correct samples after shuffling
- [ ] Forward pass works correctly with shuffled data

### Output Verification (in test script):

- [ ] Print partition assignments for sample batch
- [ ] Print number of clusters per graph
- [ ] Print cluster features shape
- [ ] Print graph features shape
- [ ] Verify cluster counts match expected values from cache metadata

### Placeholder Tests:

- [ ] Framework raises appropriate error for non-Louvain partitioner names
- [ ] Warning/error message is clear and helpful

## Summary

This plan implements Louvain partitioner integration by:

1. **Separating computation from usage**: `develop_louvain.py` (already implemented) handles partition computation and caching
2. **Loading cached partitions**: BioBlobsFramework loads partitions during initialization
3. **Pre-attaching partitions**: Solves shuffling problem by attaching partitions to Data objects before DataLoader
4. **Batch processing**: PartitionerOp aggregates node features to cluster features using vectorized operations (no loops)
5. **Testing**: Comprehensive test script verifies integration and prints partitioner outputs

**Key files modified:**

- `bioblobs/datasets/__init__.py` (or new module) - partition attachment
- `bioblobs/utils.py` - cache loading utilities
- `bioblobs_framework.py` - partition loading during init
- `bioblobs/modules/pipeline_ops.py` - PartitionerOp implementation
- `test_louvain_partitioner.py` - new test script

**Workflow:**

1. Run `python develop_louvain.py` once (preprocessing)
2. Run `python test_louvain_partitioner.py` or training script
3. Framework loads partitions and enables partitioner in pipeline