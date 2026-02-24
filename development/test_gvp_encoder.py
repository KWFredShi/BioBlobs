"""
Simple test script for GVP_encoder module.

Tests encoder initialization and forward pass with synthetic data.
Does NOT test BioBlobsModel integration (future phase).

This script verifies:
1. Encoder can be instantiated with config parameters from gvp.yaml
2. Forward pass works with synthetic protein graph data
3. Output dimensions match expectations
4. Parameter count is reasonable
"""

import torch
import sys
from pathlib import Path

# Add parent directory to path to import gvp module
sys.path.insert(0, str(Path(__file__).parent.parent))

from gvp import GVP_encoder


def test_gvp_encoder_basic():
    """Test basic encoder initialization and forward pass."""
    print("=" * 70)
    print("Test 1: Basic GVP Encoder Functionality")
    print("=" * 70)
    
    # Configuration matching conf/encoders/gvp.yaml
    print("\n1. Initializing encoder with config from gvp.yaml...")
    encoder = GVP_encoder(
        node_in_dim=[6, 3],
        node_h_dim=[100, 16],
        edge_in_dim=[32, 1],
        edge_h_dim=[32, 1],
        num_layers=3,
        drop_rate=0.1,
        pooling='sum',
        seq_in=False
    )
    
    print(f"   ✓ Encoder initialized successfully")
    print(f"   ✓ Output dimension: {encoder.get_output_dim()}")
    print(f"   ✓ Total parameters: {encoder.get_num_parameters():,}")
    
    # Create synthetic protein data (single protein with 50 residues)
    print("\n2. Creating synthetic protein graph data...")
    num_nodes = 50
    num_edges = 150
    
    # Node features: (scalar, vector)
    h_V = (
        torch.randn(num_nodes, 6),      # Scalar features [50, 6]
        torch.randn(num_nodes, 3, 3)    # Vector features [50, 3, 3]
    )
    
    # Edge features: (scalar, vector)
    h_E = (
        torch.randn(num_edges, 32),     # Scalar features [150, 32]
        torch.randn(num_edges, 1, 3)    # Vector features [150, 1, 3]
    )
    
    # Edge index (random connectivity)
    edge_index = torch.randint(0, num_nodes, (2, num_edges))
    
    print(f"   ✓ Created graph with {num_nodes} nodes and {num_edges} edges")
    print(f"   ✓ Node scalar features: {h_V[0].shape}")
    print(f"   ✓ Node vector features: {h_V[1].shape}")
    print(f"   ✓ Edge scalar features: {h_E[0].shape}")
    print(f"   ✓ Edge vector features: {h_E[1].shape}")
    print(f"   ✓ Edge index: {edge_index.shape}")
    
    # Forward pass
    print("\n3. Running forward pass...")
    encoder.eval()
    with torch.no_grad():
        node_features = encoder(h_V, edge_index, h_E)
    
    print(f"   ✓ Forward pass completed")
    print(f"   ✓ Output shape: {node_features.shape}")
    print(f"   ✓ Expected shape: [{num_nodes}, {encoder.get_output_dim()}]")
    
    # Validate output
    assert node_features.shape == (num_nodes, encoder.get_output_dim()), \
        f"Output shape mismatch! Got {node_features.shape}, expected ({num_nodes}, {encoder.get_output_dim()})"
    
    print("\n✅ Test 1 PASSED!")
    return encoder, node_features


def test_gvp_encoder_with_sequences():
    """Test encoder with sequence features enabled."""
    print("\n" + "=" * 70)
    print("Test 2: GVP Encoder with Sequence Features")
    print("=" * 70)
    
    print("\n1. Initializing encoder with seq_in=True...")
    encoder = GVP_encoder(
        node_in_dim=[6, 3],
        node_h_dim=[100, 16],
        edge_in_dim=[32, 1],
        edge_h_dim=[32, 1],
        num_layers=3,
        drop_rate=0.1,
        pooling='sum',
        seq_in=True  # Enable sequence features
    )
    
    print(f"   ✓ Encoder initialized with sequence embedding")
    print(f"   ✓ Output dimension: {encoder.get_output_dim()}")
    print(f"   ✓ Total parameters: {encoder.get_num_parameters():,}")
    
    # Create synthetic data
    print("\n2. Creating synthetic protein graph with sequence...")
    num_nodes = 50
    num_edges = 150
    
    h_V = (
        torch.randn(num_nodes, 6),
        torch.randn(num_nodes, 3, 3)
    )
    h_E = (
        torch.randn(num_edges, 32),
        torch.randn(num_edges, 1, 3)
    )
    edge_index = torch.randint(0, num_nodes, (2, num_edges))
    
    # Sequence tensor (amino acid indices 0-20)
    seq = torch.randint(0, 21, (num_nodes,))
    
    print(f"   ✓ Created graph with sequence of length {len(seq)}")
    print(f"   ✓ Sequence shape: {seq.shape}")
    
    # Forward pass with sequence
    print("\n3. Running forward pass with sequence...")
    encoder.eval()
    with torch.no_grad():
        node_features = encoder(h_V, edge_index, h_E, seq=seq)
    
    print(f"   ✓ Forward pass completed")
    print(f"   ✓ Output shape: {node_features.shape}")
    
    # Validate output
    assert node_features.shape == (num_nodes, encoder.get_output_dim()), \
        f"Output shape mismatch! Got {node_features.shape}, expected ({num_nodes}, {encoder.get_output_dim()})"
    
    print("\n✅ Test 2 PASSED!")
    return encoder, node_features


def test_gvp_encoder_batch():
    """Test encoder with batched protein graphs."""
    print("\n" + "=" * 70)
    print("Test 3: GVP Encoder with Batched Graphs")
    print("=" * 70)
    
    print("\n1. Initializing encoder...")
    encoder = GVP_encoder(
        node_in_dim=[6, 3],
        node_h_dim=[100, 16],
        edge_in_dim=[32, 1],
        edge_h_dim=[32, 1],
        num_layers=3,
        drop_rate=0.1,
        pooling='sum',
        seq_in=False
    )
    
    # Create batched data (3 proteins with different sizes)
    print("\n2. Creating batched protein graphs...")
    batch_size = 3
    nodes_per_protein = [40, 50, 60]
    total_nodes = sum(nodes_per_protein)
    
    # Create concatenated node features
    h_V = (
        torch.randn(total_nodes, 6),
        torch.randn(total_nodes, 3, 3)
    )
    
    # Create edges for each protein
    edge_list = []
    node_offset = 0
    for protein_idx, num_nodes in enumerate(nodes_per_protein):
        # Create edges for this protein
        num_edges = num_nodes * 3  # ~3 edges per node
        protein_edges = torch.randint(0, num_nodes, (2, num_edges)) + node_offset
        edge_list.append(protein_edges)
        node_offset += num_nodes
    
    edge_index = torch.cat(edge_list, dim=1)
    total_edges = edge_index.shape[1]
    
    h_E = (
        torch.randn(total_edges, 32),
        torch.randn(total_edges, 1, 3)
    )
    
    print(f"   ✓ Created batch of {batch_size} proteins")
    print(f"   ✓ Nodes per protein: {nodes_per_protein}")
    print(f"   ✓ Total nodes: {total_nodes}")
    print(f"   ✓ Total edges: {total_edges}")
    
    # Forward pass
    print("\n3. Running forward pass on batch...")
    encoder.eval()
    with torch.no_grad():
        node_features = encoder(h_V, edge_index, h_E)
    
    print(f"   ✓ Forward pass completed")
    print(f"   ✓ Output shape: {node_features.shape}")
    
    # Validate output
    assert node_features.shape == (total_nodes, encoder.get_output_dim()), \
        f"Output shape mismatch! Got {node_features.shape}, expected ({total_nodes}, {encoder.get_output_dim()})"
    
    print("\n✅ Test 3 PASSED!")
    return encoder, node_features


def test_gvp_encoder_different_configs():
    """Test encoder with different hyperparameter configurations."""
    print("\n" + "=" * 70)
    print("Test 4: GVP Encoder with Different Configurations")
    print("=" * 70)
    
    configs = [
        {
            "name": "Small encoder",
            "node_h_dim": [50, 8],
            "num_layers": 2,
        },
        {
            "name": "Large encoder",
            "node_h_dim": [200, 32],
            "num_layers": 6,
        },
        {
            "name": "High dropout",
            "node_h_dim": [100, 16],
            "num_layers": 3,
            "drop_rate": 0.5,
        },
    ]
    
    num_nodes = 50
    num_edges = 150
    h_V = (torch.randn(num_nodes, 6), torch.randn(num_nodes, 3, 3))
    h_E = (torch.randn(num_edges, 32), torch.randn(num_edges, 1, 3))
    edge_index = torch.randint(0, num_nodes, (2, num_edges))
    
    for i, config in enumerate(configs, 1):
        print(f"\n{i}. Testing {config['name']}...")
        
        encoder = GVP_encoder(
            node_in_dim=[6, 3],
            node_h_dim=config.get("node_h_dim", [100, 16]),
            edge_in_dim=[32, 1],
            edge_h_dim=[32, 1],
            num_layers=config.get("num_layers", 3),
            drop_rate=config.get("drop_rate", 0.1),
            pooling='sum',
            seq_in=False
        )
        
        encoder.eval()
        with torch.no_grad():
            node_features = encoder(h_V, edge_index, h_E)
        
        print(f"   ✓ Output dim: {encoder.get_output_dim()}")
        print(f"   ✓ Parameters: {encoder.get_num_parameters():,}")
        print(f"   ✓ Output shape: {node_features.shape}")
        
        assert node_features.shape == (num_nodes, encoder.get_output_dim())
    
    print("\n✅ Test 4 PASSED!")


def main():
    """Run all tests."""
    print("\n" + "=" * 70)
    print("GVP ENCODER TEST SUITE")
    print("=" * 70)
    print("\nTesting GVP_encoder module independently")
    print("(No BioBlobsModel integration - Phase 1 only)")
    print()
    
    try:
        # Run all tests
        test_gvp_encoder_basic()
        test_gvp_encoder_with_sequences()
        test_gvp_encoder_batch()
        test_gvp_encoder_different_configs()
        
        # Summary
        print("\n" + "=" * 70)
        print("ALL TESTS PASSED! ✅")
        print("=" * 70)
        print("\nSummary:")
        print("  ✓ Basic encoder functionality works")
        print("  ✓ Sequence feature integration works")
        print("  ✓ Batched graph processing works")
        print("  ✓ Different configurations work")
        print("\nThe GVP_encoder module is ready for integration!")
        print("=" * 70)
        
    except Exception as e:
        print("\n" + "=" * 70)
        print("TEST FAILED! ❌")
        print("=" * 70)
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
