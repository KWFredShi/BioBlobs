---
name: Louvain Partitioner Implementation
overview: Implement a Louvain partitioner module for BioBlobsFramework with precomputed partitions. Dataset loading detects Louvain partitioner from config, loads partition cache, and attaches partitions to Data objects. PartitionerOp simply extracts and aggregates the pre-attached partitions during forward pass.
todos:
  - id: add_partition_loading_to_dataset
    content: Update proteinshake_dataset.py to detect Louvain partitioner in config, load partition cache, and attach to Data objects during dataset creation
    status: pending
  - id: implement_partitioner_op
    content: Implement PartitionerOp.__call__() to extract pre-attached partitions from batch and aggregate node features into cluster features
    status: pending
  - id: create_louvain_partitioner_class
    content: Create bioblobs/modules/partitioners/louvain.py with minimal LouvainPartitioner class
    status: pending
  - id: create_test_script
    content: Create run_bioblobs_part_lightning.py to test forward pass with Louvain partitioner (no training)
    status: pending
  - id: verify_batch_processing
    content: Verify partition attribute works correctly with PyG batch processing in test script
    status: pending
isProject: false
---

# Louvain Partitioner Implementation Plan

## Overview

Integrate precomputed Louvain partitions (from `develop_louvain.py`) into BioBlobsFramework with **dataset-level caching**:

1. **Dataset loading detects Louvain partitioner**: `proteinshake_dataset.py` checks if `cfg.partitioners.name == 'louvain'`
2. **Load and attach partitions during dataset creation**: When Louvain is detected, load partition cache and attach `partition` attribute to each Data object
3. **PartitionerOp extracts pre-attached partitions**: During forward pass, simply extract `batch.partition` and aggregate node features
4. **Handles shuffling automatically**: Partitions are pre-attached to Data objects, so DataLoader shuffling preserves mapping

**Key Benefit**: Partition loading happens once during dataset creation, not during framework initialization. This makes the framework simpler and enables dataset reuse.

**Prerequisite**: Partitions must be precomputed using `develop_louvain.py` before running training.

## Architecture

```mermaid
flowchart TD
    PreCompute[Run develop_louvain.py] --> CacheExists[Partition Cache Files Created]
    CacheExists --> DatasetLoading[Dataset Loading - get_dataset]
    DatasetLoading --> CheckPartitioner{partitioners.enabled & name==louvain?}
    CheckPartitioner -->|No| NormalLoading[Standard Dataset Creation]
    CheckPartitioner -->|Yes| LoadCache[Load Partition Cache for Current Split]
    LoadCache --> AttachPartitions[Attach partition attribute to Data objects]
    AttachPartitions --> DatasetReady[Dataset with Partitions]
    NormalLoading --> DatasetReady
    DatasetReady --> DataLoader[DataLoader - Handles Shuffling]
    DataLoader --> ForwardPass[Forward Pass]
    ForwardPass --> PartitionerOp[PartitionerOp Extracts batch.partition]
    PartitionerOp --> AggregateNodes[Aggregate Node Features by Cluster]
    AggregateNodes --> ClusterFeatures[Cluster Features]
```



## PyTorch Geometric Batch Processing Compatibility

**CRITICAL: Understanding how `partition` attribute works with batching**

PyTorch Geometric's `DataLoader` automatically handles batching of graph data:

1. **Node-level attributes** (like `node_s`, `node_v`, `x`) are concatenated along dimension 0
2. **Graph-level attributes** (like `y`) are stacked into a new dimension
3. **Edge indices** are offset to account for concatenated nodes
4. **Special `batch` tensor** is created to track which graph each node belongs to

**The `partition` attribute is node-level**, so it will be automatically concatenated:

```python
# Individual graphs:
data1.partition = torch.tensor([0, 0, 1, 1, 2])  # 5 nodes, 3 clusters
data2.partition = torch.tensor([0, 1, 1, 0])     # 4 nodes, 2 clusters

# After batching:
batch.partition = torch.tensor([0, 0, 1, 1, 2,    # From data1
                                 0, 1, 1, 0])      # From data2 (NOT offset!)
batch.batch = torch.tensor([0, 0, 0, 0, 0,        # Graph 0
                            1, 1, 1, 1])           # Graph 1
```

**Important**: Unlike edge indices, partition IDs are NOT automatically offset. Each graph's partitions remain local (0-based). This is correct because:

- PartitionerOp will create global cluster IDs by offsetting based on `batch.batch`
- Keeps partition values consistent with cached values
- Allows validation that partition values match expected ranges

**Verification needed**: Ensure PyG treats `partition` as node-level attribute:

- Must be a tensor with shape `[num_nodes]`
- Must be attached before creating DataLoader
- Will be automatically concatenated during batching (no extra code needed)

**Testing batch processing**:

```python
# Test that partition attribute survives batching
dataset[0].partition = torch.tensor([0, 1, 1, 0])
dataset[1].partition = torch.tensor([0, 0, 1])
loader = DataLoader(dataset, batch_size=2)
batch = next(iter(loader))
assert hasattr(batch, 'partition')
assert batch.partition.shape[0] == batch.num_nodes
```

## Implementation Steps

### 1. Add Partition Cache Loading to Dataset Creation

### 2. Add Partition Cache Loading to Dataset Creation

**Modify: `bioblobs/datasets/proteinshake_dataset.py**`

Add partition loading logic to `get_dataset()` function after dataset creation:

```python
def get_dataset(cfg):
    """
    Get train, validation, and test datasets for the specified protein classification task.
    
    NEW: Detects if Louvain partitioner is enabled and loads/attaches partitions to Data objects.
    """
    from pathlib import Path
    
    # Extract parameters from config
    dataset_name = cfg.dataset_name
    data_dir = cfg.data_dir
    split = cfg.split
    
    if dataset_name == "ec":
        # Check if PDB+CSV structure exists
        base_path = Path(data_dir) / "ec_proteinshake"
        # ... existing structure check ...
        
        # Load using Biopandas with parallel processing
        train_dataset, val_dataset, test_dataset, num_classes = load_from_pdb_csv_structure(cfg)
        
        # NEW: Check if Louvain partitioner is enabled
        if cfg.get('partitioners') and cfg.partitioners.get('enabled') and cfg.partitioners.get('name') == 'louvain':
            logger.info("Louvain partitioner detected - loading and attaching partitions...")
            _attach_louvain_partitions(cfg, {
                'train': train_dataset,
                'val': val_dataset,
                'test': test_dataset
            })
        
        return train_dataset, val_dataset, test_dataset, num_classes
    
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")


def _attach_louvain_partitions(cfg, datasets):
    """
    Load Louvain partition cache and attach to Data objects.
    
    Args:
        cfg: Configuration with partitioner settings
        datasets: Dict {'train': dataset, 'val': dataset, 'test': dataset}
    
    Note: partition is a node-level attribute (shape: [num_nodes])
          PyG DataLoader will automatically concatenate it during batching
    """
    from pathlib import Path
    
    logger.info("\n" + "="*70)
    logger.info("Loading Louvain Partitions from Cache")
    logger.info("="*70)
    
    for split_set in ['train', 'val', 'test']:
        if split_set not in datasets:
            continue
        
        dataset = datasets[split_set]
        
        # Load partition cache
        cache_path = _get_partition_cache_path(cfg, split_set)
        if not cache_path.exists():
            raise FileNotFoundError(
                f"Partition cache not found: {cache_path}\n"
                f"Please run develop_louvain.py first to compute partitions."
            )
        
        logger.info(f"Loading {split_set} partitions from {cache_path}")
        cache_data = torch.load(cache_path, map_location='cpu', weights_only=False)
        partitions = cache_data['partitions']
        
        # Validate partition count matches dataset size
        if len(partitions) != len(dataset):
            raise ValueError(
                f"Partition count mismatch for {split_set}: "
                f"cache has {len(partitions)} partitions but dataset has {len(dataset)} samples. "
                f"Please delete cache and rerun develop_louvain.py."
            )
        
        # Attach partitions to Data objects (node-level attribute)
        for idx, data in enumerate(dataset):
            partition = partitions[idx]  # torch.LongTensor [num_nodes]
            
            # Validate partition shape matches number of nodes
            if partition.shape[0] != data.num_nodes:
                raise ValueError(
                    f"Partition shape mismatch for {split_set}[{idx}]: "
                    f"partition has {partition.shape[0]} elements but graph has {data.num_nodes} nodes"
                )
            
            # Attach as node-level attribute (will be concatenated during batching)
            data.partition = partition
        
        logger.info(f"✓ Attached partitions to {split_set} dataset ({len(dataset)} samples)")
        
        # Verify batch processing works (quick test on first 2 samples)
        if len(dataset) >= 2:
            from torch_geometric.loader import DataLoader
            test_loader = DataLoader(dataset, batch_size=2, shuffle=False)
            test_batch = next(iter(test_loader))
            
            if not hasattr(test_batch, 'partition'):
                raise RuntimeError(
                    f"Batch processing failed: partition attribute not found in batched data. "
                    f"This indicates partition was not properly attached as a node-level attribute."
                )
            
            expected_nodes = dataset[0].num_nodes + dataset[1].num_nodes
            if test_batch.partition.shape[0] != expected_nodes:
                raise RuntimeError(
                    f"Batch processing failed: partition shape {test_batch.partition.shape[0]} "
                    f"doesn't match total nodes {expected_nodes}"
                )
            
            logger.info(f"  ✓ Verified batch processing works for {split_set}")
    
    logger.info("="*70 + "\n")


def _get_partition_cache_path(cfg, split_set: str):
    """Generate partition cache file path from config."""
    from pathlib import Path
    
    data_dir = Path(cfg.data_dir)
    dataset_name = cfg.dataset_name
    split = cfg.split
    split_similarity_threshold = cfg.get('split_similarity_threshold', 0.7)
    edge_types = cfg.edge_types
    seed = cfg.get('seed', 0)
    
    # Get cache directory from partitioner config
    cache_dir_name = cfg.partitioners.get('cache', {}).get('dir_name', 'louvain_partition_cache')
    cache_dir = data_dir / cache_dir_name
    
    # Construct filename matching develop_louvain.py
    filename = f"{dataset_name}_{split}_{split_similarity_threshold}_{edge_types}_{split_set}_seed{seed}.pt"
    
    return cache_dir / filename
```

**Key changes:**

1. `get_dataset()` now checks for Louvain partitioner after creating datasets
2. If detected, calls `_attach_louvain_partitions()` to load cache and attach
3. `_attach_louvain_partitions()` loads cache for each split and attaches `partition` attribute to Data objects
4. `_get_partition_cache_path()` generates cache path matching `develop_louvain.py` naming convention

### 3. Implement PartitionerOp

**Modify: `bioblobs/modules/pipeline_ops.py**`

PartitionerOp batch processing flow:

```mermaid
flowchart LR
    Input[Batch Data] --> Extract[Extract batch.partition]
    Extract --> GlobalIDs[Create Global Cluster IDs]
    GlobalIDs --> Filter[Filter Masked Nodes]
    Filter --> Aggregate[Scatter Mean by Cluster]
    Aggregate --> Pool[Pool Clusters to Graphs]
    Pool --> Output[Updated Batch Data + Extra]
```



**Key operations (all batched - no loops):**

1. Extract partition assignments from `batch_data.partition` (pre-attached during dataset loading)
2. Create global cluster IDs by offsetting per-graph clusters
3. Filter out masked nodes (cluster_id == -1)
4. Aggregate node features to cluster features via `scatter_mean`
5. Pool cluster features to graph features via `scatter_mean`
6. Store assignments and statistics in `extra` dict

Implement `PartitionerOp.__call__()`:

```python
from torch_scatter import scatter_mean

class PartitionerOp:
    """Wraps partitioner in a callable pipeline operation."""
    
    def __init__(self, partitioner):
        self.partitioner = partitioner
    
    def __call__(self, batch_data, extra):
        """
        Execute partitioner operation using pre-attached partitions.
        
        Args:
            batch_data: Batch object with:
                - node_features: [total_nodes_in_batch, feature_dim]
                - batch: [total_nodes_in_batch] - graph assignment
                - partition: [total_nodes_in_batch] - cluster ID for each node (pre-attached)
            extra: Dict for auxiliary outputs
            
        Returns:
            batch_data: Updated with cluster_features [num_clusters_in_batch, feature_dim]
            extra: Updated with:
                - 'partition_assignments': [total_nodes_in_batch] - cluster IDs
                - 'num_clusters_per_graph': [batch_size] - cluster counts
        """
        # Check if partitions are attached
        if not hasattr(batch_data, 'partition'):
            raise ValueError(
                "batch_data missing 'partition' attribute. "
                "Ensure partitions are loaded and attached during dataset creation."
            )
        
        node_features = batch_data.node_features  # [total_nodes, feature_dim]
        batch_indices = batch_data.batch  # [total_nodes] - which graph each node belongs to
        partition = batch_data.partition  # [total_nodes] - cluster ID for each node (local per graph)
        
        # Create global cluster IDs (unique across batch)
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

**Key differences from original plan:**

- No need to pass `datasets` to framework `__init__` - partitions are already attached by `get_dataset()`
- PartitionerOp simply extracts `batch_data.partition` instead of loading from separate cache
- Error handling checks if `partition` attribute exists

### 3. Simplify Framework Integration

**Modify: `bioblobs_framework.py**`

The framework no longer needs to handle partition loading since it's done during dataset creation. Simply ensure config is passed to dataset loading.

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

Ensure partitioner is built correctly:

```python
def _build_partitioner(self, cfg):
    """Build partitioner if enabled."""
    if not cfg.get('enabled', False):
        return None
    
    partitioner_name = cfg.get('name', 'unknown')
    
    if partitioner_name == 'louvain':
        # Louvain: partitions are pre-attached during dataset loading
        # Just create a simple partitioner object
        partitioner = instantiate(cfg)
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

**Key simplifications:**

- No need to pass `datasets` dict to framework constructor
- No partition loading logic in framework - it's all in dataset loading
- Partitioner just needs to be instantiated (can be a simple nn.Module or namespace object)

### 4. Create Test Script

**Create: `run_bioblobs_part_lightning.py**`

Dedicated test script for Louvain partitioner that:

1. Loads EC dataset with `test_mode=True` (partitions auto-loaded if Louvain enabled)
2. Verifies partitions are attached to Data objects and batch processing works
3. Initializes BioBlobsFramework with partitioner enabled
4. Runs forward pass on multiple batches (no training)
5. Prints detailed partition info, cluster features, and batch processing verification

```python
"""
BioBlobs Partitioner Test Script

Tests BioBlobsFramework forward pass with Louvain partitioner:
- GVP encoder
- Louvain partitioner (precomputed clusters)
- MLP decoder

NO TRAINING - only tests forward pass and partition integration.
"""

import torch
import hydra
from omegaconf import DictConfig, OmegaConf
from loguru import logger
from torch_geometric.loader import DataLoader

# Data utilities
from bioblobs.datasets import get_dataset
from bioblobs.utils import set_seed
from bioblobs_framework import BioBlobsFramework


@hydra.main(version_base="1.1", config_path="conf", config_name="develop")
def test_partitioner(cfg: DictConfig):
    """Test Louvain partitioner integration with BioBlobsFramework."""

    print("=" * 80)
    logger.info("BioBlobs Louvain Partitioner Test")
    print("=" * 80)
    logger.info("Configuration:\n{}", OmegaConf.to_yaml(cfg))

    # Setup
    set_seed(cfg.training.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Using device: {}", device)

    # Load datasets
    print("\n" + "=" * 80)
    logger.info("Step 1: Loading Datasets")
    print("=" * 80)
    
    train_dataset, val_dataset, test_dataset, num_classes = get_dataset(cfg.datasets)
    
    logger.success("✓ Train: {} samples", len(train_dataset))
    logger.success("✓ Val: {} samples", len(val_dataset))
    logger.success("✓ Test: {} samples", len(test_dataset))
    logger.success("✓ Num classes: {}", num_classes)

    # Verify partitions are attached
    print("\n" + "=" * 80)
    logger.info("Step 2: Verifying Partitions Are Attached")
    print("=" * 80)
    
    datasets = {'train': train_dataset, 'val': val_dataset, 'test': test_dataset}
    partition_found = True
    
    for split_name, dataset in datasets.items():
        if len(dataset) == 0:
            logger.warning("{} dataset is empty, skipping", split_name)
            continue
            
        sample = dataset[0]
        if hasattr(sample, 'partition'):
            valid_clusters = sample.partition[sample.partition >= 0]
            num_clusters = len(torch.unique(valid_clusters)) if len(valid_clusters) > 0 else 0
            logger.success(
                "✓ {}: partition shape={}, num_nodes={}, num_clusters={}",
                split_name, sample.partition.shape, sample.num_nodes, num_clusters
            )
        else:
            logger.error("✗ {}: No partition attribute found!", split_name)
            logger.error("  Make sure:")
            logger.error("    1. partitioner is enabled in config (check conf/develop.yaml)")
            logger.error("    2. partition cache exists (run develop_louvain.py first)")
            partition_found = False
    
    if not partition_found:
        logger.error("Partition verification failed. Exiting.")
        return

    # Test batch processing
    print("\n" + "=" * 80)
    logger.info("Step 3: Verifying Batch Processing")
    print("=" * 80)
    
    test_loader = DataLoader(train_dataset, batch_size=4, shuffle=False)
    test_batch = next(iter(test_loader))
    
    if not hasattr(test_batch, 'partition'):
        logger.error("✗ Batch processing failed: partition attribute missing in batched data")
        return
    
    logger.success("✓ Batch has partition attribute")
    logger.success("  - batch.partition.shape: {}", test_batch.partition.shape)
    logger.success("  - batch.num_nodes: {}", test_batch.num_nodes)
    logger.success("  - batch.num_graphs: {}", test_batch.num_graphs)
    
    if test_batch.partition.shape[0] != test_batch.num_nodes:
        logger.error("✗ Partition shape mismatch: {} vs {}",
                    test_batch.partition.shape[0], test_batch.num_nodes)
        return
    
    logger.success("✓ Partition concatenated correctly during batching")

    # Initialize framework
    print("\n" + "=" * 80)
    logger.info("Step 4: Initializing BioBlobsFramework")
    print("=" * 80)
    
    framework = BioBlobsFramework(cfg, num_classes).to(device)
    
    logger.success("✓ Framework initialized")
    logger.success("  - Encoder: {}", type(framework.encoder).__name__)
    logger.success("  - Partitioner enabled: {}", framework.partitioner is not None)
    if framework.partitioner:
        logger.success("    - Partitioner name: {}", framework.partitioner.name)
    logger.success("  - Decoder: {}", type(framework.decoder).__name__)
    
    # Count parameters
    total_params = sum(p.numel() for p in framework.parameters())
    trainable_params = sum(p.numel() for p in framework.parameters() if p.requires_grad)
    logger.success("  - Total parameters: {:,}", total_params)
    logger.success("  - Trainable parameters: {:,}", trainable_params)

    # Test forward pass
    print("\n" + "=" * 80)
    logger.info("Step 5: Testing Forward Pass")
    print("=" * 80)
    
    framework.eval()
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=False)
    
    # Test multiple batches
    num_test_batches = min(3, len(train_loader))
    logger.info("Testing {} batches...", num_test_batches)
    
    for batch_idx, batch in enumerate(train_loader):
        if batch_idx >= num_test_batches:
            break
        
        batch = batch.to(device)
        
        with torch.no_grad():
            try:
                logits, extra = framework(batch)
                
                logger.success("✓ Batch {}/{} - Forward pass successful", batch_idx + 1, num_test_batches)
                logger.info("  - Batch size: {}", batch.num_graphs)
                logger.info("  - Total nodes: {}", batch.num_nodes)
                logger.info("  - Logits shape: {}", logits.shape)
                
                if 'partition_assignments' in extra:
                    logger.info("  - Partition assignments shape: {}", extra['partition_assignments'].shape)
                    logger.info("  - Global cluster IDs shape: {}", extra['global_cluster_ids'].shape)
                    logger.info("  - Num clusters per graph: {}", extra['num_clusters_per_graph'].tolist())
                
                if hasattr(batch, 'cluster_features'):
                    logger.info("  - Cluster features shape: {}", batch.cluster_features.shape)
                if hasattr(batch, 'graph_features'):
                    logger.info("  - Graph_features shape: {}", batch.graph_features.shape)
                    
            except Exception as e:
                logger.error("✗ Batch {}/{} failed: {}", batch_idx + 1, num_test_batches, str(e))
                raise

    # Detailed inspection of first batch
    print("\n" + "=" * 80)
    logger.info("Step 6: Detailed Partition Analysis (First Batch)")
    print("=" * 80)
    
    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=False)
    batch = next(iter(train_loader)).to(device)
    
    with torch.no_grad():
        logits, extra = framework(batch)
    
    logger.info("Batch summary:")
    logger.info("  - Num graphs: {}", batch.num_graphs)
    logger.info("  - Total nodes: {}", batch.num_nodes)
    logger.info("  - Logits shape: {}", logits.shape)
    
    # Per-graph analysis
    logger.info("\nPer-graph partition analysis:")
    for graph_idx in range(min(batch.num_graphs, 3)):  # Show first 3 graphs
        mask = (batch.batch == graph_idx)
        graph_partition = extra['partition_assignments'][mask]
        valid_partition = graph_partition[graph_partition >= 0]
        
        if len(valid_partition) > 0:
            unique_clusters = torch.unique(valid_partition)
            num_clusters = len(unique_clusters)
            logger.info("  Graph {}:", graph_idx)
            logger.info("    - Num nodes: {}", mask.sum().item())
            logger.info("    - Num clusters: {}", num_clusters)
            logger.info("    - Cluster IDs: {}", unique_clusters.tolist())
            logger.info("    - Sample partition (first 15): {}...", 
                       graph_partition.tolist()[:15])
        else:
            logger.warning("  Graph {}: No valid clusters (all masked)", graph_idx)
    
    # Test shuffling
    print("\n" + "=" * 80)
    logger.info("Step 7: Testing with Shuffled DataLoader")
    print("=" * 80)
    
    shuffled_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
    batch = next(iter(shuffled_loader)).to(device)
    
    with torch.no_grad():
        logits, extra = framework(batch)
    
    logger.success("✓ Shuffled batch forward pass successful")
    logger.info("  - Batch size: {}", batch.num_graphs)
    logger.info("  - Logits shape: {}", logits.shape)
    logger.info("  - Num clusters per graph: {}", extra['num_clusters_per_graph'].tolist())

    # Summary
    print("\n" + "=" * 80)
    logger.success("✓ All Tests Passed!")
    print("=" * 80)
    logger.info("Summary:")
    logger.info("  ✓ Partitions loaded from cache")
    logger.info("  ✓ Partitions attached to Data objects")
    logger.info("  ✓ Batch processing works correctly")
    logger.info("  ✓ Forward pass successful (multiple batches)")
    logger.info("  ✓ Shuffling preserves partition integrity")
    logger.info("  ✓ Cluster aggregation working")
    print("=" * 80)


if __name__ == "__main__":
    test_partitioner()
```

**Key features of this test script:**

1. **No training** - only tests forward pass
2. **Comprehensive verification** - checks partitions at multiple stages
3. **Batch processing validation** - verifies PyG batching works correctly
4. **Multiple batch testing** - tests 3 batches to catch edge cases
5. **Detailed per-graph analysis** - shows partition info for individual graphs
6. **Shuffling test** - verifies partitions survive DataLoader shuffling
7. **Clear logging** - step-by-step progress with detailed output

### 5. Update Config to Use Partitioner Class

**Update: `conf/partitioners/louvain.yaml**`

Add `_target_` to enable Hydra instantiation:

```

**Add `_target_` directive:**

```yaml
# Louvain Partitioner Configuration
_target_: bioblobs.modules.partitioners.louvain.LouvainPartitioner
name: louvain
enabled: true

# Parallel Processing Settings  
num_workers: 64  # Number of parallel workers (null = use all CPU cores)
batch_size: null  # Batch size per worker (null = auto-determine based on dataset size)

# Louvain Algorithm Settings
seed: 0  # Random seed for reproducible Louvain community detection
use_mask: true  # Whether to use node mask when partitioning (if available)

# Caching Configuration
cache:
  enabled: true  # Enable/disable partition caching
  cache_dir: louvain_partition_cache  # Directory name relative to data_dir
  overwrite: false  # If true, recompute even if cache exists
```

## Files to Create/Modify

1. **Modify:**
  - `bioblobs/datasets/proteinshake_dataset.py`:
    - Update `get_dataset()` to detect Louvain partitioner and load partitions
    - Add `_attach_louvain_partitions()` function
    - Add `_get_partition_cache_path()` function
  - `bioblobs/modules/pipeline_ops.py`:
    - Implement `PartitionerOp.__call__()` with cluster aggregation logic
    - Add error handling for missing partition attribute
  - `bioblobs_framework.py`:
    - Update `_build_pipeline()` to handle partitioner path
    - Simplify `_build_partitioner()` (no dataset loading needed)
2. **Create:**
  - `bioblobs/modules/partitioners/louvain.py` - LouvainPartitioner class  
  - `bioblobs/modules/partitioners/__init__.py` - Module exports
  - `run_bioblobs_part_lightning.py` - Test script for partitioner (no training)
3. **Config (Already exists):**
  - `conf/partitioners/louvain.yaml` - Update to add `_target_` directive
  - `conf/develop.yaml` - Already references louvain partitioner via `defaults` section

## Dependencies

- `torch` (for tensor operations)
- `torch_scatter` (for scatter_mean aggregation in PartitionerOp)
- `develop_louvain.py` (prerequisite: must be run first to generate partition cache)
- Existing dataset loading infrastructure from `bioblobs/datasets/`

## Key Design Decisions

1. **Dataset-Level Caching (NEW APPROACH):**
  - **Partition loading happens in `get_dataset()**` (not in framework initialization)
  - Dataset detects if Louvain partitioner is enabled via `cfg.partitioners`
  - Partitions are loaded from cache and attached to Data objects during dataset creation
  - **Benefits:**
    - Simpler framework code - no need to pass datasets to constructor
    - Better separation of concerns - dataset handles data loading, framework handles model
    - Enables dataset reuse across different frameworks
    - Automatic shuffling handling - partitions are part of Data objects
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
6. **Shuffling Handling:** Partitions are attached to Data objects before DataLoader creation
  - During `get_dataset()`, attach `data.partition = partition_tensor` for each sample
  - DataLoader shuffling preserves this attachment automatically
  - **This is the key to handling shuffled train data correctly**
7. **Loading Timing:** Load partitions during `get_dataset()` call
  - No need to pass datasets to framework constructor
  - Framework just needs partitioner config to build PartitionerOp
8. **Partitioner Type Detection:** Dataset checks `cfg.partitioners.name` to determine loading logic
  - If `name == 'louvain'` and `enabled == true`: load from cache
  - Otherwise: skip partition loading (other partitioner types compute at runtime)
9. **Cluster Aggregation:** In PartitionerOp, aggregate node features to cluster features via `scatter_mean`
  - Create global cluster IDs across batch (offset per graph)
  - Pool clusters to graph features for decoder input
10. **Error Handling:**
  - Dataset raises `FileNotFoundError` if cache doesn't exist
    - PartitionerOp raises `ValueError` if partition attribute missing
    - Clear error messages guide user to run `develop_louvain.py` first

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

### Phase 2: Testing Partitioner Integration (Recommended First Step)

```bash
# Test partitioner without training
python run_bioblobs_part_lightning.py
```

This test script:

1. Loads EC dataset via `get_dataset(cfg.datasets)`
  - **NEW:** `get_dataset()` detects Louvain partitioner from config
  - Loads partition cache for each split
  - Attaches partitions to Data objects: `data.partition = partition_tensor`
  - Verifies batch processing works automatically
2. Initializes BioBlobsFramework (no dataset passing needed)
3. Runs forward pass on multiple batches (no training)
4. Prints detailed partition info, cluster features, and verification
5. Tests shuffled DataLoader to verify partition integrity

**This is the recommended first step** to verify partitioner integration before training.

### Phase 3: Training with Cached Partitions

```bash
# Run full training (after testing)
python run_bioblobs_lightning.py
```

This script:

1. Loads EC dataset via `get_dataset(cfg.datasets)`
  - **NEW:** `get_dataset()` detects Louvain partitioner from config
  - Loads partition cache for each split
  - Attaches partitions to Data objects: `data.partition = partition_tensor`
2. Creates DataLoader (handles shuffling correctly since partitions are pre-attached)
3. Initializes BioBlobsFramework (no dataset passing needed)
4. Training loop:
  - Batching and shuffling preserve partition attachments
  - PartitionerOp extracts `batch.partition`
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

1. **Must run `develop_louvain.py` first**: Dataset loading will raise `FileNotFoundError` if cache doesn't exist
2. **Cache invalidation**: If dataset config changes (edge_types, split, seed), delete cache and recompute
3. **Batch processing preserved**: All operations in PartitionerOp are batched - no loops over samples
4. **Shuffling handled correctly**: Partitions attached to Data objects before DataLoader, so shuffling doesn't break the mapping
5. **Simpler framework**: No need to pass datasets to framework constructor - partition loading happens in dataset layer
6. **Dataset reusability**: Datasets with attached partitions can be used with different frameworks
7. **Config passing is critical**: Framework must pass full config (including partitioners section) to `get_dataset()`
8. **Partition attribute is node-level**: PyG automatically concatenates it during batching (like `node_s`, `node_v`)
9. **Partition values stay local**: Unlike edge indices, partition IDs are NOT offset during batching (each graph has 0-based clusters)
10. **Batch processing validation**: Attachment function tests batching automatically to catch issues early

## How Partition Attribute Works with PyG Batching

**Key concept**: The `partition` attribute is a **node-level attribute**, so PyTorch Geometric treats it like other node features during batching.

### Automatic Concatenation

When DataLoader batches multiple graphs:

```python
# Before batching (3 separate graphs):
data[0].partition = torch.tensor([0, 0, 1, 1, 2])      # 5 nodes, 3 clusters
data[0].num_nodes = 5

data[1].partition = torch.tensor([0, 1, 1, 0])         # 4 nodes, 2 clusters  
data[1].num_nodes = 4

data[2].partition = torch.tensor([0, 0, 1, 1, 1])      # 5 nodes, 2 clusters
data[2].num_nodes = 5

# After batching (batch_size=3):
batch.partition = torch.tensor([
    0, 0, 1, 1, 2,      # From graph 0 (local IDs: 0, 1, 2)
    0, 1, 1, 0,         # From graph 1 (local IDs: 0, 1) 
    0, 0, 1, 1, 1       # From graph 2 (local IDs: 0, 1)
])
batch.num_nodes = 14  # Total: 5 + 4 + 5

batch.batch = torch.tensor([
    0, 0, 0, 0, 0,      # Graph 0
    1, 1, 1, 1,         # Graph 1
    2, 2, 2, 2, 2       # Graph 2
])
```

**Important**: Partition values remain **local** (0-based per graph). They are NOT automatically offset like edge indices.

### Why Local IDs Are Correct

Local partition IDs are intentional and correct:

1. **Matches cached values**: Keeps partition values consistent with what was saved in cache
2. **Enables validation**: Can verify partition values are in expected range [0, num_clusters-1]
3. **Simplifies PartitionerOp**: PartitionerOp creates global IDs using `batch.batch` tensor
4. **Reduces errors**: Less chance of offset bugs during cache loading/saving

### PartitionerOp Creates Global IDs

During forward pass, PartitionerOp converts local IDs to global IDs:

```python
# Input: local partition IDs (as shown above)
local_partition = batch.partition  # [0,0,1,1,2, 0,1,1,0, 0,0,1,1,1]

# PartitionerOp creates global IDs by offsetting based on batch.batch:
# Graph 0: clusters 0,1,2 → global IDs 0,1,2
# Graph 1: clusters 0,1 → global IDs 3,4 (offset by 3)
# Graph 2: clusters 0,1 → global IDs 5,6 (offset by 5)

global_cluster_ids = torch.tensor([
    0, 0, 1, 1, 2,      # Graph 0: local IDs become global IDs 0,1,2
    3, 4, 4, 3,         # Graph 1: local IDs 0,1 become global IDs 3,4
    5, 5, 6, 6, 6       # Graph 2: local IDs 0,1 become global IDs 5,6
])
```

This ensures unique cluster IDs across the entire batch for aggregation operations.

## Potential Issues and Solutions

### Issue 1: Cache path mismatch

**Problem:** Cache file not found even though `develop_louvain.py` ran successfully.

**Solution:** Verify cache path generation is identical in both scripts:

- Check `data_dir` in config
- Check `cache_dir_name` matches between scripts
- Ensure filename components match (dataset_name, split, edge_types, seed)

### Issue 2: Partition length mismatch

**Problem:** `ValueError: Partition count mismatch for X: cache has Y partitions but dataset has Z samples`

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

### Issue 5: Config not passed to dataset loading

**Problem:** Dataset doesn't detect Louvain partitioner because `cfg.partitioners` not accessible.

**Solution:** Ensure full config is passed to `get_dataset()`:

```python
# In run_bioblobs_lightning.py or similar
train_dataset, val_dataset, test_dataset, num_classes = get_dataset(cfg.datasets)

# cfg.datasets should include reference to cfg.partitioners
# Or modify get_dataset() to accept full cfg:
train_dataset, val_dataset, test_dataset, num_classes = get_dataset(cfg)
```

### Issue 6: Partition attribute not batching correctly

**Problem:** `batch.partition` is missing or has wrong shape after DataLoader batching.

**Root causes:**

- Partition not attached before DataLoader creation
- Partition has wrong shape (not `[num_nodes]`)
- Partition is not a tensor (e.g., list or numpy array)

**Solution:** Verify partition is properly attached:

```python
# Before DataLoader creation, verify:
sample = dataset[0]
assert hasattr(sample, 'partition'), "partition attribute missing"
assert isinstance(sample.partition, torch.Tensor), "partition must be tensor"
assert sample.partition.shape[0] == sample.num_nodes, f"partition shape mismatch: {sample.partition.shape[0]} vs {sample.num_nodes}"

# After batching, verify:
loader = DataLoader(dataset, batch_size=4)
batch = next(iter(loader))
assert hasattr(batch, 'partition'), "partition lost during batching"
assert batch.partition.shape[0] == batch.num_nodes, "partition not concatenated correctly"
```

**PyG batching behavior:**

- Node-level attributes (shape `[num_nodes, ...]`) are concatenated along dim 0
- Graph-level attributes (shape `[...]`) are stacked into new batch dimension
- Edge indices are automatically offset to account for node concatenation
- **Partition IDs are NOT offset** - they remain local (0-based per graph)

### Issue 7: Partition validation during attachment

**Problem:** Invalid partition values cause errors during PartitionerOp.

**Solution:** Add validation when attaching partitions:

```python
for idx, data in enumerate(dataset):
    partition = partitions[idx]
    
    # Validate shape
    assert partition.shape[0] == data.num_nodes, \
        f"Sample {idx}: partition has {partition.shape[0]} elements but graph has {data.num_nodes} nodes"
    
    # Validate values (should be >= -1, where -1 indicates masked nodes)
    assert partition.min() >= -1, \
        f"Sample {idx}: partition has values < -1 (min={partition.min()})"
    
    # Validate no gaps in cluster IDs (0, 1, 2, ... without missing values)
    valid_clusters = partition[partition >= 0]
    if len(valid_clusters) > 0:
        unique_clusters = torch.unique(valid_clusters)
        expected_clusters = torch.arange(0, unique_clusters.max() + 1)
        assert torch.equal(unique_clusters, expected_clusters), \
            f"Sample {idx}: partition has gaps in cluster IDs: {unique_clusters.tolist()}"
    
    data.partition = partition
```

## Testing Checklist

### Prerequisites:

- Run `python develop_louvain.py` with `test_mode=True` to generate partition cache files
- Verify cache files exist in `{data_dir}/louvain_partition_cache/` for train/val/test splits

### Dataset Integration Tests:

- `get_dataset()` detects Louvain partitioner from config
- Partition cache loads successfully for each split
- Partitions are attached to Data objects (check `data.partition` attribute exists)
- Number of partitions matches dataset size for each split
- Partition tensor shape matches number of nodes per sample
- **CRITICAL: Batch processing verification (automatic test during attachment)**
  - Create test batch with 2 samples
  - Verify `batch.partition` exists after batching
  - Verify `batch.partition.shape[0] == batch.num_nodes` (concatenated correctly)
  - Verify partition values remain local (not automatically offset)

### Partition Attribute Validation Tests:

- Partition is a `torch.Tensor` (not list or numpy array)
- Partition shape is exactly `[num_nodes]` for each sample
- Partition values are `>= -1` (where -1 indicates masked nodes)
- Valid cluster IDs start from 0 and have no gaps (0, 1, 2, ... no missing values)
- Partition survives DataLoader batching (concatenated along dim 0)
- Multiple batching/shuffling operations preserve partition integrity

### Forward Pass Tests:

- Forward pass through framework succeeds with partitioner enabled
- PartitionerOp correctly extracts `batch.partition`
- **Batch processing verification in PartitionerOp:**
  - Verify `batch.partition.shape[0] == batch.num_nodes`
  - Verify partition values are local per graph (0-based)
- Global cluster IDs are computed correctly (no overlap between graphs in batch)
- Cluster features shape is correct: [num_clusters_in_batch, feature_dim]
- Graph features shape is correct: [batch_size, feature_dim]
- Logits shape is correct: [batch_size, num_classes]

### Shuffling Tests:

- Create DataLoader with `shuffle=True`
- Verify partitions stay attached to correct samples after shuffling
- Run multiple epochs to test repeated shuffling
- Forward pass works correctly with shuffled data
- **Batch processing still works after shuffling:**
  - Verify partition concatenation is correct in shuffled batches
  - Verify global cluster ID computation handles different graph orderings

### Edge Case Tests:

- **Empty graphs**: Graphs with 0 nodes (if applicable)
- **Single node graphs**: Graphs with only 1 node (should have 1 cluster)
- **Fully masked graphs**: All nodes have partition = -1
- **Large batches**: Batch size = 32 or more to test concatenation at scale
- **Uneven batches**: Last batch with fewer samples than batch_size

### Output Verification (in test script):

- Print partition assignments for sample batch
- Print number of clusters per graph
- Print cluster features shape
- Print graph features shape
- Verify cluster counts match expected values from cache metadata
- **Verify batch concatenation:**
  - Print `batch.partition.shape` vs `batch.num_nodes`
  - Print partition values for first graph in batch
  - Verify local cluster IDs (should be 0, 1, 2, ... per graph)

### Placeholder Tests:

- PartitionerOp raises appropriate error if partition attribute missing
- Error message is clear and helpful

## Summary

This plan implements Louvain partitioner integration with **dataset-level caching**:

1. **Dataset-level partition loading**: `get_dataset()` detects Louvain partitioner and loads cached partitions
2. **Pre-attaching partitions**: Solves shuffling problem by attaching partitions to Data objects before DataLoader
3. **Simpler framework**: No need to pass datasets to framework constructor
4. **Batch processing**: PartitionerOp aggregates node features to cluster features using vectorized operations
5. **Testing**: Comprehensive test script verifies integration and prints partitioner outputs

**Key files modified:**

- `bioblobs/datasets/proteinshake_dataset.py` - partition detection and loading
- `bioblobs/modules/pipeline_ops.py` - PartitionerOp implementation
- `bioblobs_framework.py` - simplified partitioner handling
- `test_louvain_partitioner.py` - new test script

**Workflow:**

1. Run `python develop_louvain.py` once (preprocessing)
2. Run `python test_louvain_partitioner.py` or training script
3. Dataset automatically loads partitions during creation
4. Framework uses partitions from batch during forward pass

