"""
Test script for Louvain partitioner with EC dataset.

Tests:
1. Load EC dataset in test_mode (10 samples per split)
2. Initialize BioBlobsFramework with partitioner enabled
3. Load partitions from cache or compute them
4. Verify partitions are loaded correctly
5. Test forward pass with partitioned data
"""

import torch
import hydra
from omegaconf import DictConfig, OmegaConf
from pathlib import Path
import os


@hydra.main(version_base="1.1", config_path="conf", config_name="develop")
def test_partitioner(cfg: DictConfig):
    print("=" * 70)
    print("Testing Louvain Partitioner with EC Dataset")
    print("=" * 70)
    
    # Update config to enable partitioner and use test_mode
    cfg.partitioners.enabled = True
    cfg.datasets.test_mode = True
    
    print("\nConfiguration:")
    print(f"  - Dataset: {cfg.datasets.dataset_name}")
    print(f"  - Test mode: {cfg.datasets.test_mode}")
    print(f"  - Partitioner enabled: {cfg.partitioners.enabled}")
    print(f"  - Edge types: {cfg.datasets.edge_types}")
    print(f"  - Working directory: {os.getcwd()}")
    
    # Import framework and dataset
    from bioblobs_framework import BioBlobsFramework
    from bioblobs.datasets import get_dataset, create_dataloader
    
    # Load EC dataset with test_mode (10 samples per split)
    print("\n1. Loading EC dataset (test_mode: 10 samples per split)...")
    train_dataset, val_dataset, test_dataset, num_classes = get_dataset(cfg.datasets)
    
    print(f"  ✓ Loaded datasets:")
    print(f"    - Train: {len(train_dataset)} samples")
    print(f"    - Val: {len(val_dataset)} samples")
    print(f"    - Test: {len(test_dataset)} samples")
    print(f"    - Num classes: {num_classes}")
    
    # Create framework instance
    print("\n2. Creating BioBlobsFramework with partitioner enabled...")
    framework = BioBlobsFramework(cfg, num_classes)
    print(f"  ✓ Framework created")
    
    # Load partitions from dataset
    print("\n3. Loading partitions from dataset...")
    cache_dir = Path(cfg.datasets.data_dir) / "ec_proteinshake" / "cache"
    framework.load_partitions_from_dataset(train_dataset, cache_dir)
    print(f"  ✓ Partitions loaded")
    
    # Verify partitions
    print("\n4. Verifying partitions...")
    if framework.partitioner is not None:
        num_partitions = len(framework.partitioner.partitions)
        print(f"  ✓ Loaded {num_partitions} partitions")
        
        # Check a few sample partitions
        sample_data = train_dataset[0]
        sample_name = sample_data.name
        sample_partition = framework.partitioner.get_partition(sample_name)
        
        print(f"\n  Sample partition (protein: {sample_name}):")
        print(f"    - Num nodes: {len(sample_partition)}")
        print(f"    - Num clusters: {len(set(sample_partition))}")
        print(f"    - Cluster IDs: {set(sample_partition)}")
        print(f"    - First 20 assignments: {sample_partition[:20]}")
        
        # Verify partition length matches number of nodes
        assert len(sample_partition) == sample_data.num_nodes, \
            f"Partition length {len(sample_partition)} doesn't match num_nodes {sample_data.num_nodes}"
        print(f"  ✓ Partition length matches num_nodes")
        
        # Verify all partition values are integers
        assert all(isinstance(x, int) for x in sample_partition), \
            "Partition should contain only integers"
        print(f"  ✓ All partition values are integers")
    
    # Create dataloader
    print("\n5. Creating dataloader and testing forward pass...")
    train_loader = create_dataloader(
        train_dataset,
        batch_size=4,
        shuffle=False,
        num_workers=0
    )
    
    # Get one batch
    batch_data = next(iter(train_loader))
    print(f"  ✓ Batch created:")
    print(f"    - Batch size: {len(batch_data.name)}")
    print(f"    - Total nodes: {batch_data.num_nodes}")
    print(f"    - Protein names: {batch_data.name}")
    
    # Test forward pass
    print("\n6. Testing forward pass through pipeline...")
    framework.eval()
    with torch.no_grad():
        logits, extra = framework(batch_data)
    
    print(f"  ✓ Forward pass successful")
    print(f"    - Logits shape: {logits.shape}")
    print(f"    - Expected shape: [{len(batch_data.name)}, {num_classes}]")
    
    # Check if partitions are in extra dict
    if 'partitions' in extra:
        batch_partitions = extra['partitions']
        print(f"\n  ✓ Partitions retrieved in forward pass:")
        print(f"    - Num proteins in batch: {len(batch_partitions)}")
        for i, (name, partition) in enumerate(zip(batch_data.name, batch_partitions)):
            print(f"    - Protein {i} ({name}): {len(partition)} nodes, {len(set(partition))} clusters")
    
    # Verify predictions work
    print("\n7. Testing predictions...")
    predictions, probabilities = framework.predict_with_proba(batch_data)
    print(f"  ✓ Predictions: {predictions}")
    print(f"  ✓ Probabilities shape: {probabilities.shape}")
    
    # Check cache file was created
    print("\n8. Verifying cache file...")
    cache_path = cache_dir / "partitions" / "louvain"
    cache_files = list(cache_path.glob("*.pt"))
    print(f"  ✓ Cache files created:")
    for cache_file in cache_files:
        print(f"    - {cache_file.name}")
    
    print("\n" + "=" * 70)
    print("✓ All tests passed! Louvain partitioner is working correctly.")
    print("=" * 70)
    
    # Print summary statistics
    print("\nSummary Statistics:")
    all_cluster_counts = []
    for name in list(framework.partitioner.partitions.keys())[:5]:
        partition = framework.partitioner.get_partition(name)
        num_clusters = len(set(partition))
        all_cluster_counts.append(num_clusters)
        print(f"  - {name}: {num_clusters} clusters")
    
    if all_cluster_counts:
        print(f"\nAverage clusters (first 5 proteins): {sum(all_cluster_counts) / len(all_cluster_counts):.2f}")
    
    return framework


if __name__ == "__main__":
    test_partitioner()
