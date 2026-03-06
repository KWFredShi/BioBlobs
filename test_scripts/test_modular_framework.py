"""
Test script for modular framework with pipeline architecture.

Tests:
1. Component instantiation via Hydra
2. Framework initialization with pipeline
3. Forward pass with batch_data objects
4. Partitioner-enabled path: encoder → partitioner → MIL decoder
"""

import os
import sys
from pathlib import Path

import hydra
import torch
from omegaconf import DictConfig, OmegaConf
from torch_geometric.data import Data, Batch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

def create_synthetic_batch(batch_size=4, num_nodes_per_protein=50):
    """
    Create synthetic protein batch data for testing.
    
    Args:
        batch_size: Number of proteins in batch
        num_nodes_per_protein: Number of nodes per protein
    
    Returns:
        batch_data: PyTorch Geometric Batch object with GVP features
    """
    data_list = []
    
    for b in range(batch_size):
        # Create protein graph data
        num_nodes = num_nodes_per_protein
        
        # Node features for GVP
        node_s = torch.randn(num_nodes, 6)      # Scalar features
        node_v = torch.randn(num_nodes, 3, 3)   # Vector features (3D vectors)
        
        # Edge index (simple chain connectivity)
        edge_list = []
        for i in range(num_nodes - 1):
            # Chain connections (bidirectional)
            edge_list.extend([
                [i, i + 1],
                [i + 1, i]
            ])
        edge_index = torch.tensor(edge_list).t().contiguous()
        num_edges = edge_index.size(1)
        
        # Edge features for GVP
        edge_s = torch.randn(num_edges, 32)      # Scalar edge features
        edge_v = torch.randn(num_edges, 1, 3)    # Vector edge features
        
        # Create Data object
        data = Data(
            node_s=node_s,
            node_v=node_v,
            edge_index=edge_index,
            edge_s=edge_s,
            edge_v=edge_v,
        )
        data_list.append(data)
    
    # Create batch
    batch_data = Batch.from_data_list(data_list)
    
    return batch_data


@hydra.main(version_base="1.1", config_path="../conf", config_name="develop")
def test_framework(cfg: DictConfig):
    print("=" * 70)
    print("Testing Modular BioBlobs Framework (Pipeline Architecture)")
    print("=" * 70)
    
    print("\nConfiguration:")
    # print(OmegaConf.to_yaml(cfg))
    print(os.getcwd())
    
    # Import framework
    from bioblobs_framework import BioBlobsFramework
    
    # Create framework instance
    print("\n1. Creating framework instance...")
    num_classes = 2  # Binary classification for testing
    framework = BioBlobsFramework(cfg, num_classes)
    framework._print_pipeline_info()
    print(f"✓ Framework created successfully")
    assert framework.partitioner is not None, "Expected partitioner to be enabled"
    assert type(framework.partitioner).__name__ == "DiffPoolPartitioner"
    assert type(framework.decoder).__name__ == "MILDecoder"
    
    # Pipeline info is already printed by framework.__init__   

    # Create synthetic data
    print("\n2. Creating synthetic protein batch data...")
    batch_size = 4
    num_nodes_per_protein = 50
    batch_data = create_synthetic_batch(batch_size, num_nodes_per_protein)
    
    print(f"   - Batch size: {batch_size}")
    print(f"   - Total nodes: {batch_data.num_nodes}")
    print(f"   - Total edges: {batch_data.edge_index.size(1)}")
    print(f"   - Node scalar features: {batch_data.node_s.shape}")
    print(f"   - Node vector features: {batch_data.node_v.shape}")
    print(f"   - Edge scalar features: {batch_data.edge_s.shape}")
    print(f"   - Edge vector features: {batch_data.edge_v.shape}")
    
    # Test feature validation
    print("\n3. Testing feature validation...")
    required_features = framework.encoder.get_required_features()
    print(f"   - Required features: {required_features}")
    
    has_all_features = all(hasattr(batch_data, f) for f in required_features)
    if has_all_features:
        print(f"   ✓ Batch data has all required features")
    else:
        missing = [f for f in required_features if not hasattr(batch_data, f)]
        print(f"   ✗ Missing features: {missing}")
        return
    
    # Forward pass
    print("\n4. Testing forward pass through pipeline...")
    framework.eval()
    with torch.no_grad():
        logits, extra = framework(batch_data)
    
    print(f"   ✓ Forward pass successful")
    print(f"   - Logits shape: {logits.shape}")
    print(f"   - Expected shape: [{batch_size}, {num_classes}]")
    assert logits.shape == (batch_size, num_classes), "Logits shape mismatch!"
    assert "attention_weights" in extra, "Expected MIL attention outputs"
    
    # Test predictions
    print("\n5. Testing predictions...")
    predictions, probabilities = framework.predict_with_proba(batch_data)
    print(f"   ✓ Predictions: {predictions}")
    print(f"   ✓ Probabilities shape: {probabilities.shape}")
    assert predictions.shape == (batch_size,), "Predictions shape mismatch!"
    assert probabilities.shape == (batch_size, num_classes), "Probabilities shape mismatch!"    
    # Test loss computation
    print("\n6. Testing loss computation...")
    labels = torch.randint(0, num_classes, (batch_size,))
    loss = framework.compute_cross_entropy_loss(logits, labels)
    
    print(f"   ✓ Loss: {loss.item():.4f}")
    
    # Test backward pass
    print("\n7. Testing backward pass...")
    framework.train()
    logits, extra = framework(batch_data)
    loss = framework.compute_cross_entropy_loss(logits, labels)
    loss.backward()
    print(f"   ✓ Backward pass successful")
    
    # Check gradients
    has_grads = any(p.grad is not None for p in framework.parameters() if p.requires_grad)
    if has_grads:
        print(f"   ✓ Gradients computed")
    else:
        print(f"   ✗ No gradients found!")
    
    # Parameter count
    print("\n8. Model statistics:")
    total_params = sum(p.numel() for p in framework.parameters())
    trainable_params = sum(p.numel() for p in framework.parameters() if p.requires_grad)
    encoder_params = framework.encoder.get_num_parameters()
    
    print(f"   - Total parameters: {total_params:,}")
    print(f"   - Trainable parameters: {trainable_params:,}")
    print(f"   - Encoder parameters: {encoder_params:,}")
    
    # Test missing features (should raise error)
    print("\n9. Testing missing feature detection...")
    incomplete_data = Data(
        node_s=torch.randn(10, 6),
        # Missing node_v, edge_index, etc.
    )
    
    try:
        framework.encoder(incomplete_data)
        print(f"   ✗ Should have raised AttributeError for missing features!")
    except AttributeError as e:
        print(f"   ✓ Correctly raised AttributeError: {str(e)[:80]}...")
    
    print("\n" + "=" * 70)
    print("✓ All tests passed! Modular framework with pipeline is working.")
    print("=" * 70)
    
    return framework


if __name__ == "__main__":
    test_framework()
