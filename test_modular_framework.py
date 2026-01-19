"""
Simple test script to validate modular framework structure.

Tests:
1. Component instantiation via Hydra
2. Framework initialization
3. Forward pass with synthetic data
4. Simple path: encoder → pooling → decoder
"""

import torch
import hydra
from omegaconf import DictConfig, OmegaConf


@hydra.main(version_base="1.1", config_path="conf", config_name="develop")
def test_framework(cfg: DictConfig):
    print("=" * 70)
    print("Testing Modular BioBlobs Framework")
    print("=" * 70)
    
    print("\nConfiguration:")
    print(OmegaConf.to_yaml(cfg))
    
    # Import framework
    from bioblobs_framework import BioBlobsFramework
    
    # Create framework instance
    print("\n1. Creating framework instance...")
    num_classes = 2  # Binary classification for testing
    framework = BioBlobsFramework(cfg, num_classes)
    print(f"✓ Framework created successfully")
    
    # Print component status
    print("\n2. Component status:")
    print(f"   - Encoder: {type(framework.encoder).__name__}")
    print(f"   - Partitioner: {'Enabled' if framework.partitioner is not None else 'Disabled'}")
    print(f"   - Codebook: {'Enabled' if framework.codebook is not None else 'Disabled'}")
    print(f"   - Decoder: {type(framework.decoder).__name__}")
    print(f"   - Pooling strategy: {framework.pooling}")
    
    # Get encoder output dimension
    encoder_output_dim = framework.encoder.get_output_dim()
    print(f"\n3. Encoder output dimension: {encoder_output_dim}")
    
    # Create synthetic data
    print("\n4. Creating synthetic protein data...")
    batch_size = 4
    num_nodes_per_protein = 50
    total_nodes = batch_size * num_nodes_per_protein
    
    # Node features: (scalar_features, vector_features)
    h_V = (
        torch.randn(total_nodes, 6),      # Scalar features
        torch.randn(total_nodes, 3, 3),   # Vector features (3D vectors)
    )
    
    # Edge index (simple chain connectivity)
    edge_list = []
    for b in range(batch_size):
        start_idx = b * num_nodes_per_protein
        for i in range(num_nodes_per_protein - 1):
            # Chain connections (bidirectional)
            edge_list.extend([
                [start_idx + i, start_idx + i + 1],
                [start_idx + i + 1, start_idx + i]
            ])
    edge_index = torch.tensor(edge_list).t().contiguous()
    num_edges = edge_index.size(1)
    
    # Edge features: (scalar_features, vector_features)
    h_E = (
        torch.randn(num_edges, 32),      # Scalar edge features
        torch.randn(num_edges, 1, 3),    # Vector edge features
    )
    
    # Batch assignment
    batch = torch.repeat_interleave(torch.arange(batch_size), num_nodes_per_protein)
    
    print(f"   - Batch size: {batch_size}")
    print(f"   - Total nodes: {total_nodes}")
    print(f"   - Total edges: {num_edges}")
    
    # Forward pass
    print("\n5. Testing forward pass...")
    framework.eval()
    with torch.no_grad():
        logits, extra = framework(h_V, edge_index, h_E, seq=None, batch=batch)
    
    print(f"   ✓ Forward pass successful")
    print(f"   - Logits shape: {logits.shape}")
    print(f"   - Expected shape: [{batch_size}, {num_classes}]")
    assert logits.shape == (batch_size, num_classes), "Logits shape mismatch!"
    
    # Test predictions
    print("\n6. Testing predictions...")
    predictions = framework.predict(h_V, edge_index, h_E, batch=batch)
    probabilities = framework.predict_proba(h_V, edge_index, h_E, batch=batch)
    
    print(f"   ✓ Predictions: {predictions}")
    print(f"   ✓ Probabilities shape: {probabilities.shape}")
    assert predictions.shape == (batch_size,), "Predictions shape mismatch!"
    assert probabilities.shape == (batch_size, num_classes), "Probabilities shape mismatch!"
    
    # Test loss computation
    print("\n7. Testing loss computation...")
    labels = torch.randint(0, num_classes, (batch_size,))
    loss = framework.compute_loss(logits, labels)
    total_loss, metrics = framework.compute_total_loss(logits, labels, extra)
    
    print(f"   ✓ Loss: {loss.item():.4f}")
    print(f"   ✓ Total loss: {total_loss.item():.4f}")
    print(f"   ✓ Metrics: {metrics}")
    
    # Parameter count
    print("\n8. Model statistics:")
    total_params = sum(p.numel() for p in framework.parameters())
    trainable_params = sum(p.numel() for p in framework.parameters() if p.requires_grad)
    print(f"   - Total parameters: {total_params:,}")
    print(f"   - Trainable parameters: {trainable_params:,}")
    
    print("\n" + "=" * 70)
    print("✓ All tests passed! Modular framework is working correctly.")
    print("=" * 70)
    
    return framework


if __name__ == "__main__":
    test_framework()
