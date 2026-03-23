"""
Quick integration test for MIL decoder in BioBlobs framework.

Tests that MIL decoder properly integrates with:
- Framework pipeline detection
- Partitioner output handling
- Attention weight computation
"""

import torch
import sys
from pathlib import Path
from omegaconf import OmegaConf
from torch_geometric.data import Batch, Data

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bioblobs_framework import BioBlobsFramework
from bioblobs.modules.decoders.mil_decoder import MILDecoder, BlobSelfAttention
from bioblobs.modules.decoders.mil_decoder import rank_blob_importance
from bioblobs.modules.decoders.mlp_decoder import MLPDecoder
from bioblobs.modules.pipeline_ops import DecoderOp
from bioblobs.modules.partitioners.diffpool import DiffPoolPartitioner


def test_mil_decoder_standalone():
    """Test MIL decoder with synthetic partitioner output."""
    print("="*70)
    print("Test 1: MIL Decoder Standalone")
    print("="*70)
    
    decoder = MILDecoder(input_dim=100, num_classes=3, dropout=0.1)
    
    # Simulate partitioner output for 3 proteins
    # Protein 0: 5 clusters, Protein 1: 3 clusters, Protein 2: 7 clusters
    blob_features = torch.randn(15, 100)
    blob_batch = torch.tensor([0,0,0,0,0, 1,1,1, 2,2,2,2,2,2,2])
    
    # Create batch object
    class Batch:
        pass
    
    batch_data = Batch()
    batch_data.blob_features = blob_features
    batch_data.blob_batch = blob_batch
    
    # Forward pass
    logits, extra = decoder(batch_data)
    
    # Check outputs
    assert logits.shape == (3, 3), f"Expected logits shape (3, 3), got {logits.shape}"
    assert 'attention_weights' in extra, "Missing attention_weights in extra"
    assert 'blob_mask' in extra, "Missing cluster_mask in extra"
    assert 'instance_logits' in extra, "Missing instance_logits in extra"
    assert 'instance_probabilities' in extra, "Missing instance_probabilities in extra"
    
    attention = extra['attention_weights']
    mask = extra['blob_mask']
    num_clusters = extra['num_blobs_per_protein']
    
    print(f"✓ Logits shape: {logits.shape}")
    print(f"✓ Attention shape: {attention.shape}")
    print(f"✓ Clusters per protein: {num_clusters.tolist()}")
    
    # Verify attention normalization
    for i in range(3):
        n = num_clusters[i].item()
        attn_sum = attention[i, :n].sum().item()
        print(f"  Protein {i}: {n} clusters, attention sum = {attn_sum:.6f}")
        assert abs(attn_sum - 1.0) < 1e-5, f"Attention not normalized for protein {i}"
    
    print("✓ All attention weights properly normalized!\n")


def test_rank_blob_importance_helper():
    """Test ranking helper on valid and masked blobs."""
    print("=" * 70)
    print("Test 1b: Blob Ranking Helper")
    print("=" * 70)

    attention = torch.tensor(
        [
            [0.2, 0.5, 0.3, 0.0],
            [0.6, 0.4, 0.0, 0.0],
        ]
    )
    mask = torch.tensor(
        [
            [True, True, True, False],
            [True, True, False, False],
        ]
    )

    values, indices = rank_blob_importance(attention, mask, top_k=None)
    assert indices.tolist() == [[1, 2, 0], [0, 1, -1]]
    assert torch.allclose(values[0], torch.tensor([0.5, 0.3, 0.2]))
    assert torch.allclose(values[1, :2], torch.tensor([0.6, 0.4]))

    top_values, top_indices = rank_blob_importance(attention, mask, top_k=2)
    assert top_indices.tolist() == [[1, 2], [0, 1]]
    assert torch.allclose(top_values[0], torch.tensor([0.5, 0.3]))

    clamped_values, clamped_indices = rank_blob_importance(attention, mask, top_k=10)
    assert clamped_indices.tolist() == [[1, 2, 0], [0, 1, -1]]
    assert torch.allclose(clamped_values[0], torch.tensor([0.5, 0.3, 0.2]))

    try:
        rank_blob_importance(attention, mask, top_k=0)
    except ValueError:
        print("✓ Invalid top_k rejected")
    else:
        raise AssertionError("Expected rank_blob_importance to reject top_k=0")

    print("✓ Blob ranking helper passed\n")


def test_decoder_op_mil_detection():
    """Test that DecoderOp correctly detects MIL decoder."""
    print("="*70)
    print("Test 2: DecoderOp MIL Detection")
    print("="*70)
    
    # Create MIL decoder
    mil_decoder = MILDecoder(input_dim=100, num_classes=3)
    decoder_op = DecoderOp(mil_decoder)
    
    assert decoder_op.is_mil == True, "DecoderOp failed to detect MIL decoder"
    print("✓ DecoderOp correctly detected MIL decoder")
    
    # Test with standard decoder
    from bioblobs.modules.decoders.mlp_decoder import MLPDecoder
    mlp_decoder = MLPDecoder(input_dim=100, num_classes=3)
    decoder_op_mlp = DecoderOp(mlp_decoder)
    
    assert decoder_op_mlp.is_mil == False, "DecoderOp incorrectly detected MLP as MIL"
    print("✓ DecoderOp correctly identified non-MIL decoder\n")


def test_framework_uses_mlp_without_partitioner():
    """Partitioner-disabled configs should always resolve to MLP."""
    print("=" * 70)
    print("Test 2b: Framework Decoder Fallback")
    print("=" * 70)

    cfg = OmegaConf.create(
            {
                "encoders": {
                    "name": "esm2_static",
                    "_target_": (
                        "bioblobs.modules.encoders.precomputed_encoder."
                        "PrecomputedNodeFeatureEncoder"
                ),
                "model_name": "facebook/esm2_t6_8M_UR50D",
                "output_dim": 16,
            },
            "partitioners": {"enabled": False},
            "codebooks": {"enabled": False},
            "decoders": {
                "_target_": "bioblobs.modules.decoders.mil_decoder.MILDecoder",
                "dropout": 0.1,
                "return_attention": True,
                "num_blobs_per_protein": None,
            },
            "pooling": "mean",
        }
    )

    framework = BioBlobsFramework(cfg, num_classes=3)
    assert isinstance(framework.decoder, MLPDecoder), (
        "Expected framework to use MLPDecoder when partitioner is disabled"
    )

    batch = Batch.from_data_list(
        [
            Data(node_features=torch.randn(4, 16)),
            Data(node_features=torch.randn(6, 16)),
        ]
    )
    logits, extra = framework(batch)

    assert logits.shape == (2, 3), f"Expected logits shape (2, 3), got {logits.shape}"
    assert "attention_weights" not in extra, "MIL-specific outputs should not be present"
    print("✓ Framework selected MLPDecoder and completed the baseline path\n")


def test_framework_uses_mil_with_partitioner():
    """Partitioner-enabled configs should always resolve to MIL."""
    print("=" * 70)
    print("Test 2c: Framework Decoder Promotion")
    print("=" * 70)

    cfg = OmegaConf.create(
            {
                "encoders": {
                    "name": "esm2_static",
                    "_target_": (
                        "bioblobs.modules.encoders.precomputed_encoder."
                        "PrecomputedNodeFeatureEncoder"
                ),
                "model_name": "facebook/esm2_t6_8M_UR50D",
                "output_dim": 16,
            },
            "partitioners": {
                "_target_": "bioblobs.modules.partitioners.diffpool.DiffPoolPartitioner",
                "enabled": True,
                "max_clusters": 4,
                "hidden_dim": 8,
                "pooling": "mean",
            },
            "codebooks": {"enabled": False},
            "decoders": {
                "_target_": "bioblobs.modules.decoders.mlp_decoder.MLPDecoder",
                "hidden_multipliers": [2],
                "drop_rate": 0.0,
            },
            "pooling": "mean",
        }
    )

    framework = BioBlobsFramework(cfg, num_classes=3)
    assert isinstance(framework.decoder, MILDecoder), (
        "Expected framework to use MILDecoder when partitioner is enabled"
    )

    def make_graph(num_nodes):
        if num_nodes <= 1:
            edge_index = torch.empty((2, 0), dtype=torch.long)
        else:
            edges = []
            for i in range(num_nodes - 1):
                edges.extend([[i, i + 1], [i + 1, i]])
            edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        return Data(
            node_features=torch.randn(num_nodes, 16),
            edge_index=edge_index,
            mask=torch.ones(num_nodes, dtype=torch.bool),
        )

    batch = Batch.from_data_list([make_graph(5), make_graph(7)])
    logits, extra = framework(batch)

    assert logits.shape == (2, 3), f"Expected logits shape (2, 3), got {logits.shape}"
    assert "attention_weights" in extra, "MIL outputs should be present"
    print("✓ Framework selected MILDecoder and completed the partitioner path\n")


def test_mil_gradient_flow():
    """Test gradient flow through MIL decoder."""
    print("="*70)
    print("Test 3: Gradient Flow")
    print("="*70)
    
    decoder = MILDecoder(input_dim=100, num_classes=3, dropout=0.1)
    
    # Create synthetic data
    blob_features = torch.randn(10, 100, requires_grad=True)
    blob_batch = torch.tensor([0,0,0, 1,1,1,1, 2,2,2])
    
    class Batch:
        pass
    batch_data = Batch()
    batch_data.blob_features = blob_features
    batch_data.blob_batch = blob_batch
    
    # Forward pass
    logits, extra = decoder(batch_data)
    
    # Compute loss
    labels = torch.tensor([0, 1, 2])
    loss = torch.nn.functional.cross_entropy(logits, labels)
    
    # Backward pass
    loss.backward()
    
    # Check gradients
    assert blob_features.grad is not None, "No gradient on blob_features"
    grad_norm = blob_features.grad.norm().item()
    print(f"✓ Gradient norm: {grad_norm:.4f}")
    
    # Check all decoder parameters have gradients
    all_grads = all(p.grad is not None for p in decoder.parameters() if p.requires_grad)
    assert all_grads, "Some decoder parameters missing gradients"
    print("✓ All decoder parameters received gradients\n")


def test_variable_cluster_counts():
    """Test with edge cases (K=1, K=max, varying K)."""
    print("="*70)
    print("Test 4: Variable Cluster Counts")
    print("="*70)
    
    decoder = MILDecoder(input_dim=50, num_classes=2)
    
    # Edge case 1: All proteins have 1 cluster
    print("Testing K=1 for all proteins...")
    blob_features = torch.randn(4, 50)
    blob_batch = torch.tensor([0, 1, 2, 3])
    
    class Batch:
        pass
    batch_data = Batch()
    batch_data.blob_features = blob_features
    batch_data.blob_batch = blob_batch
    
    logits, extra = decoder(batch_data)
    attention = extra['attention_weights']
    
    # Each protein should have attention=1.0 on its single cluster
    assert torch.allclose(attention[:, 0], torch.ones(4)), "K=1 case failed"
    print("  ✓ K=1 case passed")
    
    # Edge case 2: Highly variable cluster counts
    print("Testing variable K (1, 5, 2, 10)...")
    blob_features = torch.randn(18, 50)
    blob_batch = torch.tensor(
        [0] + [1]*5 + [2]*2 + [3]*10
    )
    batch_data.blob_features = blob_features
    batch_data.blob_batch = blob_batch
    
    logits, extra = decoder(batch_data)
    num_clusters = extra['num_blobs_per_protein']
    
    assert num_clusters.tolist() == [1, 5, 2, 10], "Cluster count mismatch"
    assert extra['instance_logits'].shape == (4, 10, 2)
    assert extra['instance_probabilities'].shape == (4, 10, 2)
    print("  ✓ Variable K case passed")
    print()


def test_diffpool_to_mil_pipeline():
    """Test end-to-end DiffPool partitioner integration with MIL decoder."""
    print("=" * 70)
    print("Test 5: DiffPool -> MIL Pipeline")
    print("=" * 70)

    def make_graph(num_nodes):
        if num_nodes <= 1:
            edge_index = torch.empty((2, 0), dtype=torch.long)
        else:
            edges = []
            for i in range(num_nodes - 1):
                edges.extend([[i, i + 1], [i + 1, i]])
            edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        return Data(
            node_features=torch.randn(num_nodes, 32),
            edge_index=edge_index,
            mask=torch.ones(num_nodes, dtype=torch.bool),
        )

    batch_data = Batch.from_data_list([make_graph(6), make_graph(4), make_graph(5)])
    batch_data.node_features.requires_grad_()

    partitioner = DiffPoolPartitioner(
        input_dim=32, max_clusters=4, hidden_dim=16, pooling="mean"
    )
    decoder = MILDecoder(input_dim=32, num_classes=3, dropout=0.1)

    batch_data = partitioner(batch_data)
    logits, extra = decoder(batch_data)

    assert logits.shape == (3, 3), f"Expected logits shape (3, 3), got {logits.shape}"
    assert "attention_weights" in extra, "Missing attention weights from MIL decoder"
    assert batch_data.blob_batch.max().item() == 2, "Invalid cluster batch mapping"

    loss = (
        torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1, 2]))
        + batch_data.diffpool_loss
    )
    loss.backward()

    assert batch_data.node_features.grad is not None, "No gradient on node features"
    has_grads = any(
        p.grad is not None for p in partitioner.parameters() if p.requires_grad
    )
    assert has_grads, "DiffPool parameters did not receive gradients"
    print("✓ DiffPool -> MIL forward/backward pass succeeded\n")


def test_blob_self_attention_standalone():
    """Test BlobSelfAttention output shapes and masking behaviour."""
    print("=" * 70)
    print("Test 6: BlobSelfAttention Standalone")
    print("=" * 70)

    B, K, D = 3, 8, 64
    module = BlobSelfAttention(dim=D, dropout=0.0)
    x = torch.randn(B, K, D)

    # All blobs valid
    mask = torch.ones(B, K, dtype=torch.bool)
    out, corr = module(x, mask)
    assert out.shape == (B, K, D), f"Expected out shape {(B, K, D)}, got {out.shape}"
    assert corr.shape == (B, K, K), f"Expected corr shape {(B, K, K)}, got {corr.shape}"
    print(f"  ✓ Full-mask shapes: out={tuple(out.shape)}, corr={tuple(corr.shape)}")

    # Partial mask: last 2 blobs invalid per protein
    mask_partial = torch.ones(B, K, dtype=torch.bool)
    mask_partial[:, -2:] = False
    out_p, corr_p = module(x, mask_partial)
    assert out_p.shape == (B, K, D)
    assert corr_p.shape == (B, K, K)
    # Invalid query rows should be zeroed (no context flows out from them)
    assert corr_p[:, -2:, :].sum().item() == 0.0, "Invalid query rows should be zero"
    print("  ✓ Invalid query rows correctly zeroed in correlation matrix")

    # Gradient flows back through the module
    x_grad = x.clone().requires_grad_(True)
    out_g, _ = module(x_grad, mask)
    out_g.sum().backward()
    assert x_grad.grad is not None, "No gradient on input"
    print("  ✓ Gradients flow through BlobSelfAttention\n")


def test_mil_decoder_with_blob_interaction():
    """Test MILDecoder with use_blob_interaction=True."""
    print("=" * 70)
    print("Test 7: MILDecoder with Blob Interaction")
    print("=" * 70)

    class Batch:
        pass

    # --- use_blob_interaction=True produces blob_correlation ---
    decoder = MILDecoder(input_dim=64, num_classes=3, use_blob_interaction=True)
    blob_features = torch.randn(15, 64, requires_grad=True)
    blob_batch = torch.tensor([0, 0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2])

    batch_data = Batch()
    batch_data.blob_features = blob_features
    batch_data.blob_batch = blob_batch

    logits, extra = decoder(batch_data)
    assert logits.shape == (3, 3), f"Expected (3, 3), got {logits.shape}"
    assert 'blob_correlation' in extra, "blob_correlation missing from extra"
    K = extra['blob_correlation'].shape[1]
    assert extra['blob_correlation'].shape == (3, K, K), \
        f"Expected (3, {K}, {K}), got {extra['blob_correlation'].shape}"
    print(f"  ✓ blob_correlation shape: {tuple(extra['blob_correlation'].shape)}")

    # Gradients flow through blob_interaction parameters
    loss = torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1, 2]))
    loss.backward()
    assert blob_features.grad is not None, "No gradient on blob_features"
    interaction_params = list(decoder.mil_head.blob_interaction.parameters())
    assert all(p.grad is not None for p in interaction_params), \
        "blob_interaction parameters missing gradients"
    print("  ✓ Gradients flow through blob_interaction parameters")

    # --- use_blob_interaction=False (default) — blob_correlation absent ---
    decoder_base = MILDecoder(input_dim=64, num_classes=3, use_blob_interaction=False)
    batch_data2 = Batch()
    batch_data2.blob_features = torch.randn(15, 64)
    batch_data2.blob_batch = blob_batch
    _, extra_base = decoder_base(batch_data2)
    assert 'blob_correlation' not in extra_base, \
        "blob_correlation should be absent when use_blob_interaction=False"
    print("  ✓ blob_correlation absent when use_blob_interaction=False (backward compat)\n")


if __name__ == "__main__":
    print("\n" + "="*70)
    print("MIL Integration Tests")
    print("="*70 + "\n")
    
    try:
        test_mil_decoder_standalone()
        test_rank_blob_importance_helper()
        test_decoder_op_mil_detection()
        test_framework_uses_mlp_without_partitioner()
        test_framework_uses_mil_with_partitioner()
        test_mil_gradient_flow()
        test_variable_cluster_counts()
        test_diffpool_to_mil_pipeline()
        test_blob_self_attention_standalone()
        test_mil_decoder_with_blob_interaction()
        
        print("="*70)
        print("✅ ALL TESTS PASSED!")
        print("="*70)
        print("\nMIL decoder is ready for use in the BioBlobs framework.")
        print("Run training with: python run_bioblobs_mil.py\n")
        
    except AssertionError as e:
        print("\n" + "="*70)
        print("❌ TEST FAILED")
        print("="*70)
        print(f"Error: {e}\n")
        raise
    except Exception as e:
        print("\n" + "="*70)
        print("❌ UNEXPECTED ERROR")
        print("="*70)
        print(f"Error: {e}\n")
        raise
