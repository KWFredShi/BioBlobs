"""
BioBlobs Partitioner Test Script

Tests BioBlobsFramework forward pass with Louvain partitioner:
- GVP encoder
- Louvain partitioner (pre-computed community detection)
- MIL decoder

No training - just validates the forward pass and partition handling.
"""

import torch
import hydra
from omegaconf import DictConfig, OmegaConf
from loguru import logger

# Data utilities
from bioblobs.datasets import get_dataset, create_dataloader
from bioblobs.utils import set_seed
from bioblobs_framework import BioBlobsFramework


@hydra.main(version_base="1.1", config_path="conf", config_name="develop")
def main(cfg: DictConfig):
    """Main test function - forward pass only."""

    print("=" * 70)
    logger.info("BioBlobs Partitioner Forward Pass Test")
    print("=" * 70)
    logger.info("Configuration:\n{}", OmegaConf.to_yaml(cfg))

    # Setup
    set_seed(cfg.training.seed)
    logger.info("Using device: {}", "CUDA" if torch.cuda.is_available() else "CPU")

    # Get Hydra output directory
    from hydra.core.hydra_config import HydraConfig
    hydra_cfg = HydraConfig.get()
    output_dir = hydra_cfg.runtime.output_dir
    logger.info("Output directory: {}", output_dir)

    # Load datasets
    print("\n" + "=" * 70)
    logger.info("Loading Datasets")
    print("=" * 70)
    train_dataset, val_dataset, test_dataset, num_classes = get_dataset(cfg)
    logger.success("Train: {} samples", len(train_dataset))
    logger.success("Val: {} samples", len(val_dataset))
    logger.success("Test: {} samples", len(test_dataset))
    logger.success("Num classes: {}", num_classes)

    # Create dataloaders
    train_loader = create_dataloader(
        train_dataset,
        cfg.training.batch_size,
        cfg.training.num_workers,
        shuffle=False,
        loader_cfg=cfg.training,
    )

    # Create framework
    print("\n" + "=" * 70)
    logger.info("Creating BioBlobsFramework")
    print("=" * 70)
    framework = BioBlobsFramework(cfg, num_classes)
    
    # Count parameters
    total_params = sum(p.numel() for p in framework.parameters())
    trainable_params = sum(p.numel() for p in framework.parameters() if p.requires_grad)
    logger.success("Total parameters: {:,}", total_params)
    logger.success("Trainable parameters: {:,}", trainable_params)

    # Test forward pass
    print("\n" + "=" * 70)
    logger.info("Testing Forward Pass")
    print("=" * 70)
    
    # Get a single batch
    batch_data = next(iter(train_loader))
    logger.info("Batch size: {}", batch_data.num_graphs)
    logger.info("Total nodes: {}", batch_data.num_nodes)
    logger.info("Total edges: {}", batch_data.num_edges)
    
    # Check if partition attribute exists
    if hasattr(batch_data, 'partition'):
        logger.success("✓ Partition attribute found in batch_data")
        logger.info("  Partition shape: {}", batch_data.partition.shape)
        
        # Analyze partitions per graph
        for i in range(min(3, batch_data.num_graphs)):
            mask = batch_data.batch == i
            graph_partitions = batch_data.partition[mask]
            unique_blobs = torch.unique(graph_partitions[graph_partitions >= 0])
            num_blobs = len(unique_blobs)
            num_nodes = mask.sum().item()
            logger.info(f"  Graph {i}: {num_nodes} nodes, {num_blobs} blobs")
    else:
        logger.warning("✗ Partition attribute NOT found in batch_data")
        logger.warning("  Will fall back to single-cluster pooling")
    
    # Run forward pass
    logger.info("\nRunning forward pass...")
    framework.eval()
    
    with torch.no_grad():
        try:
            logits, extra = framework(batch_data)
            logger.success("✓ Forward pass successful!")
            
            # Check intermediate outputs (blob features from partitioner)
            if hasattr(batch_data, 'blob_features'):
                logger.success("✓ Blob features created by partitioner")
                logger.info("  blob_features shape: {}", batch_data.blob_features.shape)
                logger.info("  blob_batch shape: {}", batch_data.blob_batch.shape)

                # Analyze blob distribution
                num_blobs_total = batch_data.blob_features.shape[0]
                num_graphs = batch_data.num_graphs
                avg_blobs_per_graph = num_blobs_total / num_graphs
                logger.info("  Total blobs in batch: {}", num_blobs_total)
                logger.info("  Avg blobs per graph: {:.2f}", avg_blobs_per_graph)
            else:
                logger.info("ℹ No blob features (partitioner disabled or node-level pooling)")
            
            # Print output info
            logger.info("\nOutput shapes:")
            logger.info("  logits: {}", logits.shape)
            logger.info("  Expected: [{}, {}]", batch_data.num_graphs, num_classes)
            
            # Validate shape
            expected_shape = (batch_data.num_graphs, num_classes)
            if logits.shape == expected_shape:
                logger.success("✓ Output shape is correct!")
            else:
                logger.error("✗ Output shape mismatch!")
                logger.error("  Expected: {}", expected_shape)
                logger.error("  Got: {}", logits.shape)
            
            # Check for NaN/Inf
            if torch.isnan(logits).any():
                logger.error("✗ NaN values detected in logits!")
            elif torch.isinf(logits).any():
                logger.error("✗ Inf values detected in logits!")
            else:
                logger.success("✓ No NaN/Inf values in logits")
            
            # Print logit statistics
            logger.info("\nLogit statistics:")
            logger.info("  Min: {:.4f}", logits.min().item())
            logger.info("  Max: {:.4f}", logits.max().item())
            logger.info("  Mean: {:.4f}", logits.mean().item())
            logger.info("  Std: {:.4f}", logits.std().item())
            
            # Test prediction
            predictions = torch.argmax(logits, dim=-1)
            logger.info("\nPredictions (first 5): {}", predictions[:5].tolist())
            logger.info("Ground truth (first 5): {}", batch_data.y[:5].tolist())
            
            # Check extra dict
            if extra:
                logger.info("\nExtra outputs:")
                for key, value in extra.items():
                    if isinstance(value, torch.Tensor):
                        logger.info("  {}: {}", key, value.shape)
                    else:
                        logger.info("  {}: {}", key, type(value).__name__)
            else:
                logger.info("\nNo extra outputs (as expected)")
            
        except Exception as e:
            logger.error("✗ Forward pass failed!")
            logger.error("Error: {}", str(e))
            import traceback
            traceback.print_exc()
            return

    # Test multiple batches
    print("\n" + "=" * 70)
    logger.info("Testing Multiple Batches")
    print("=" * 70)
    
    num_test_batches = min(5, len(train_loader))
    logger.info(f"Testing {num_test_batches} batches...")
    
    batch_sizes = []
    num_blobs_per_batch = []

    with torch.no_grad():
        for i, batch in enumerate(train_loader):
            if i >= num_test_batches:
                break

            try:
                logits, _ = framework(batch)
                batch_sizes.append(batch.num_graphs)

                # Count blobs if partition exists
                if hasattr(batch, 'partition'):
                    unique_blobs = torch.unique(batch.partition[batch.partition >= 0])
                    num_blobs_per_batch.append(len(unique_blobs))

                logger.info(f"  Batch {i+1}: {batch.num_graphs} graphs, logits shape {logits.shape}")
            except Exception as e:
                logger.error(f"  Batch {i+1} failed: {e}")

    if num_blobs_per_batch:
        logger.info("\nBlob statistics across batches:")
        logger.info("  Avg blobs per batch: {:.2f}", sum(num_blobs_per_batch) / len(num_blobs_per_batch))
        logger.info("  Min blobs: {}", min(num_blobs_per_batch))
        logger.info("  Max blobs: {}", max(num_blobs_per_batch))

    print("\n" + "=" * 70)
    logger.success("Test Complete!")
    print("=" * 70)
    
    # Summary
    logger.info("Summary:")
    logger.info("  Encoder: {}", type(framework.encoder).__name__)
    logger.info("  Partitioner: {}", type(framework.partitioner).__name__ if framework.partitioner else "None")
    logger.info("  Decoder: {}", type(framework.decoder).__name__)
    logger.info("  Pipeline stages: {}", len(framework.pipeline))
    logger.info("  Tested batches: {}", num_test_batches)


if __name__ == "__main__":
    main()
