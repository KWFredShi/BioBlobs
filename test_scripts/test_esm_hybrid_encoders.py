"""
Tests for hybrid ESM + structure encoders (GVP-ESM, GearNet-ESM).

Checks:
1. GVPESMFeaturizer concatenates ESM embeddings to node_s correctly.
2. GearNetESMFeaturizer concatenates ESM embeddings to node_feat correctly.
3. GVP_encoder forward pass with augmented node_in_dim [646, 3].
4. GearNetEncoder forward pass with augmented node_in_dim 661.
5. GearNetEdgeEncoder forward pass with augmented node_in_dim 661.
6. sanitize_encoder_cfg strips ESM cache fields for hybrid encoders.
"""

from pathlib import Path
import sys
import tempfile

import torch
import torch.nn.functional as F
from torch_geometric.data import Data, Batch
from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from bioblobs.datasets.featurizers import (
    GVPESMFeaturizer,
    GearNetESMFeaturizer,
    build_featurizer,
)
from bioblobs.datasets.proteinshake_dataset import ProteinClassificationDataset
from bioblobs.modules.encoders.gvp_encoder import GVP_encoder
from bioblobs.modules.encoders.gearnet_encoder import GearNetEncoder, GearNetEdgeEncoder
from bioblobs.modules.encoders.config import resolve_encoder_name, sanitize_encoder_cfg

ESM_DIM = 640  # facebook/esm2_t30_150M_UR50D


def _toy_protein_with_esm_cache(tmp_dir: Path, num_nodes: int = 5):
    """Build a toy protein dict with a mock ESM2 cache file."""
    seq = "ACDEX"[:num_nodes]
    coords = torch.zeros((num_nodes, 4, 3), dtype=torch.float32)
    for i in range(num_nodes):
        coords[i, 0] = torch.tensor([float(i), 0.0, 0.0])
        coords[i, 1] = torch.tensor([float(i), 0.0, 0.0])
        coords[i, 2] = torch.tensor([float(i), 1.0, 0.0])
        coords[i, 3] = torch.tensor([float(i), 0.0, 1.0])

    # Write a mock ESM2 cache tensor
    esm_embedding = torch.randn(num_nodes, ESM_DIM)
    cache_path = tmp_dir / "toy_protein.pt"
    torch.save(esm_embedding, cache_path)

    return {
        "name": "toy_protein",
        "seq": seq,
        "coords": coords.tolist(),
        "label": 1,
        "resnum": list(range(1, num_nodes + 1)),
        "esm2_cache_path": str(cache_path),
    }, esm_embedding


# ---------------------------------------------------------------
# Featurization tests
# ---------------------------------------------------------------


def test_gvp_esm_featurization():
    """GVPESMFeaturizer should produce node_s of shape [N, 6 + ESM_DIM]."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        protein, esm_emb = _toy_protein_with_esm_cache(Path(tmp_dir))

        cfg = OmegaConf.create({
            "datasets": {"edge_types": "knn_2", "device": "cpu"},
            "encoders": {
                "name": "gvp_esm",
                "_target_": "bioblobs.modules.encoders.gvp_encoder.GVP_encoder",
                "num_rbf": 16,
                "num_positional_embeddings": 16,
                "edge_in_dim": [32, 1],
            },
        })
        featurizer = build_featurizer(cfg)
        assert isinstance(featurizer, GVPESMFeaturizer)

        dataset = ProteinClassificationDataset(
            [protein], num_classes=2, featurizer=featurizer
        )
        data = dataset[0]

        N = 5
        assert data.node_s.shape == (N, 6 + ESM_DIM), (
            f"Expected node_s shape ({N}, {6 + ESM_DIM}), got {data.node_s.shape}"
        )
        assert data.node_v.shape == (N, 3, 3), "node_v should be unchanged"
        assert data.edge_s.shape[1] == 32, "edge_s should be unchanged"
        assert torch.isfinite(data.node_s).all(), "node_s contains NaN/Inf"

        # Verify ESM portion matches the cache (last ESM_DIM columns)
        esm_part = data.node_s[:, 6:]
        assert torch.allclose(esm_part, esm_emb, atol=1e-5), (
            "ESM portion of node_s doesn't match cached embedding"
        )

    print("  ✓ GVP-ESM featurization passed")


def test_gearnet_esm_featurization():
    """GearNetESMFeaturizer should produce node_feat of shape [N, 21 + ESM_DIM]."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        protein, esm_emb = _toy_protein_with_esm_cache(Path(tmp_dir))

        cfg = OmegaConf.create({
            "datasets": {"edge_types": "knn_2", "device": "cpu"},
            "encoders": {
                "name": "gearnet_esm",
                "_target_": "bioblobs.modules.encoders.gearnet_encoder.GearNetEncoder",
            },
        })
        featurizer = build_featurizer(cfg)
        assert isinstance(featurizer, GearNetESMFeaturizer)

        dataset = ProteinClassificationDataset(
            [protein], num_classes=2, featurizer=featurizer
        )
        data = dataset[0]

        N = 5
        assert data.node_feat.shape == (N, 21 + ESM_DIM), (
            f"Expected node_feat shape ({N}, {21 + ESM_DIM}), got {data.node_feat.shape}"
        )
        assert data.edge_feat.shape[1] == 59, "edge_feat should be unchanged"
        assert torch.isfinite(data.node_feat).all(), "node_feat contains NaN/Inf"

        # First 21 columns should be one-hot AA encoding
        onehot_part = data.node_feat[:, :21]
        assert (onehot_part.sum(dim=-1) == 1.0).all(), "One-hot portion is not valid"

        # Last ESM_DIM columns should match the cache
        esm_part = data.node_feat[:, 21:]
        assert torch.allclose(esm_part, esm_emb, atol=1e-5), (
            "ESM portion of node_feat doesn't match cached embedding"
        )

    print("  ✓ GearNet-ESM featurization passed")


def test_gearnet_edge_esm_featurization():
    """GearNetESMFeaturizer with gearnet_edge_esm should include line-graph attrs."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        protein, _ = _toy_protein_with_esm_cache(Path(tmp_dir))

        cfg = OmegaConf.create({
            "datasets": {"edge_types": "knn_2", "device": "cpu"},
            "encoders": {
                "name": "gearnet_edge_esm",
                "_target_": "bioblobs.modules.encoders.gearnet_encoder.GearNetEdgeEncoder",
                "num_angle_bin": 8,
            },
        })
        featurizer = build_featurizer(cfg)
        assert isinstance(featurizer, GearNetESMFeaturizer)

        dataset = ProteinClassificationDataset(
            [protein], num_classes=2, featurizer=featurizer
        )
        data = dataset[0]

        assert data.node_feat.shape[1] == 21 + ESM_DIM
        assert hasattr(data, "line_edge_index"), "GearNet-Edge-ESM missing line_edge_index"
        assert hasattr(data, "angle_bins"), "GearNet-Edge-ESM missing angle_bins"

    print("  ✓ GearNet-Edge-ESM featurization passed")


# ---------------------------------------------------------------
# Forward pass tests
# ---------------------------------------------------------------


def _synthetic_gvp_esm_graph(num_nodes: int):
    """Synthetic GVP graph with ESM-augmented node_s."""
    node_s = torch.randn(num_nodes, 6 + ESM_DIM)
    node_v = torch.randn(num_nodes, 3, 3)
    edges = []
    for i in range(num_nodes - 1):
        edges.append([i, i + 1])
        edges.append([i + 1, i])
    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    num_edges = edge_index.size(1)
    edge_s = torch.randn(num_edges, 32)
    edge_v = torch.randn(num_edges, 1, 3)
    seq = torch.randint(0, 21, (num_nodes,), dtype=torch.long)
    return Data(
        node_s=node_s, node_v=node_v,
        edge_index=edge_index, edge_s=edge_s, edge_v=edge_v, seq=seq,
    )


def _synthetic_gearnet_esm_graph(num_nodes: int):
    """Synthetic GearNet graph with ESM-augmented node_feat."""
    node_tokens = torch.randint(0, 21, (num_nodes,), dtype=torch.long)
    onehot = F.one_hot(node_tokens, num_classes=21).float()
    esm = torch.randn(num_nodes, ESM_DIM)
    node_feat = torch.cat([onehot, esm], dim=-1)
    x = torch.randn(num_nodes, 3)
    edges = []
    for i in range(num_nodes - 1):
        edges.append([i, i + 1])
        edges.append([i + 1, i])
    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    num_edges = edge_index.size(1)
    edge_type = torch.randint(0, 5, (num_edges,), dtype=torch.long)
    edge_feat = torch.randn(num_edges, 59)
    return Data(
        node_feat=node_feat, edge_index=edge_index,
        edge_feat=edge_feat, edge_type=edge_type, x=x,
    )


def test_gvp_esm_forward():
    """GVP encoder with node_in_dim=[646, 3] should produce correct output."""
    encoder = GVP_encoder(
        node_in_dim=[6 + ESM_DIM, 3],
        node_h_dim=[100, 16],
        edge_in_dim=[32, 1],
        edge_h_dim=[32, 1],
        num_layers=3,
        drop_rate=0.1,
        seq_in=False,
    )
    assert encoder.get_output_dim() == 100

    batch = Batch.from_data_list([
        _synthetic_gvp_esm_graph(6),
        _synthetic_gvp_esm_graph(5),
    ])
    out = encoder(batch)
    assert hasattr(out, "node_features")
    total_nodes = batch.node_s.size(0)
    assert out.node_features.shape == (total_nodes, 100), (
        f"Unexpected shape: {out.node_features.shape}"
    )
    assert torch.isfinite(out.node_features).all()

    print("  ✓ GVP-ESM forward pass passed")


def test_gearnet_esm_forward():
    """GearNet encoder with node_in_dim=661 should produce correct output."""
    encoder = GearNetEncoder(
        node_in_dim=21 + ESM_DIM,
        edge_in_dim=59,
        hidden_dim=32,
        num_layers=2,
        num_relation=5,
        drop_rate=0.1,
        short_cut=True,
    )
    assert encoder.get_output_dim() == 32

    batch = Batch.from_data_list([
        _synthetic_gearnet_esm_graph(6),
        _synthetic_gearnet_esm_graph(5),
    ])
    out = encoder(batch)
    assert hasattr(out, "node_features")
    total_nodes = batch.node_feat.size(0)
    assert out.node_features.shape == (total_nodes, 32), (
        f"Unexpected shape: {out.node_features.shape}"
    )
    assert torch.isfinite(out.node_features).all()

    print("  ✓ GearNet-ESM forward pass passed")


def test_gearnet_edge_esm_forward():
    """GearNet-Edge encoder with node_in_dim=661 should produce correct output."""
    encoder = GearNetEdgeEncoder(
        node_in_dim=21 + ESM_DIM,
        edge_in_dim=59,
        hidden_dim=32,
        num_layers=2,
        num_relation=5,
        num_angle_bin=4,
        drop_rate=0.1,
        short_cut=True,
    )
    assert encoder.get_output_dim() == 32

    batch = Batch.from_data_list([
        _synthetic_gearnet_esm_graph(6),
        _synthetic_gearnet_esm_graph(7),
    ])
    out = encoder(batch)
    assert hasattr(out, "node_features")
    total_nodes = batch.node_feat.size(0)
    assert out.node_features.shape == (total_nodes, 32), (
        f"Unexpected shape: {out.node_features.shape}"
    )
    assert torch.isfinite(out.node_features).all()

    print("  ✓ GearNet-Edge-ESM forward pass passed")


# ---------------------------------------------------------------
# Config sanitization tests
# ---------------------------------------------------------------


def test_sanitize_strips_esm_fields_for_hybrid():
    """sanitize_encoder_cfg must strip ESM cache fields for hybrid encoders."""
    cfg = OmegaConf.create({
        "name": "gearnet_esm",
        "_target_": "bioblobs.modules.encoders.gearnet_encoder.GearNetEncoder",
        "node_in_dim": 661,
        "edge_in_dim": 59,
        "hidden_dim": 512,
        "num_layers": 6,
        "num_relation": 5,
        "drop_rate": 0.1,
        "short_cut": True,
        # ESM fields that must be stripped
        "model_name": "facebook/esm2_t30_150M_UR50D",
        "repr_layer": -1,
        "cache_dir": "esm2_static_cache",
        "cache_dtype": "float16",
        "window_size": 1022,
        "window_overlap": 128,
        "max_batch_tokens": 8192,
        "precompute_missing": True,
        "overwrite_cache": False,
        "precompute_device": "cpu",
        "output_dim": None,
    })

    clean = sanitize_encoder_cfg(cfg)

    # name must be stripped
    assert "name" not in clean

    # ESM fields must be stripped
    for field in [
        "model_name", "repr_layer", "cache_dir", "cache_dtype",
        "window_size", "window_overlap", "max_batch_tokens",
        "precompute_missing", "overwrite_cache", "precompute_device",
        "output_dim",
    ]:
        assert field not in clean, f"ESM field {field!r} was not stripped"

    # Encoder constructor fields must be preserved
    assert clean._target_ == "bioblobs.modules.encoders.gearnet_encoder.GearNetEncoder"
    assert clean.node_in_dim == 661
    assert clean.hidden_dim == 512

    print("  ✓ Config sanitization passed")


def test_sanitize_preserves_esm_fields_for_esm2_static():
    """sanitize_encoder_cfg must NOT strip ESM fields for esm2_static."""
    cfg = OmegaConf.create({
        "name": "esm2_static",
        "_target_": "bioblobs.modules.encoders.precomputed_encoder.PrecomputedNodeFeatureEncoder",
        "model_name": "facebook/esm2_t30_150M_UR50D",
        "repr_layer": -1,
        "cache_dir": "esm2_static_cache",
    })

    clean = sanitize_encoder_cfg(cfg)
    assert "model_name" in clean, "model_name should be preserved for esm2_static"
    assert "repr_layer" in clean, "repr_layer should be preserved for esm2_static"

    print("  ✓ ESM2-static config preservation passed")


def test_missing_esm_cache_raises():
    """Hybrid featurizers must raise KeyError when esm2_cache_path is missing."""
    protein = {
        "name": "no_cache",
        "seq": "ACD",
        "coords": torch.zeros((3, 4, 3)).tolist(),
        "label": 0,
        "resnum": [1, 2, 3],
        # esm2_cache_path intentionally omitted
    }

    featurizer = GVPESMFeaturizer("knn", 2, 16, 16, "cpu")
    try:
        featurizer.featurize(protein)
        raise AssertionError("Expected KeyError for missing esm2_cache_path")
    except KeyError:
        pass

    featurizer_gn = GearNetESMFeaturizer("knn", 2, "cpu")
    try:
        featurizer_gn.featurize(protein)
        raise AssertionError("Expected KeyError for missing esm2_cache_path")
    except KeyError:
        pass

    print("  ✓ Missing cache error handling passed")


if __name__ == "__main__":
    torch.manual_seed(0)
    print("=" * 70)
    print("Running hybrid ESM encoder tests")
    print("=" * 70)
    test_gvp_esm_featurization()
    test_gearnet_esm_featurization()
    test_gearnet_edge_esm_featurization()
    test_gvp_esm_forward()
    test_gearnet_esm_forward()
    test_gearnet_edge_esm_forward()
    test_sanitize_strips_esm_fields_for_hybrid()
    test_sanitize_preserves_esm_fields_for_esm2_static()
    test_missing_esm_cache_raises()
    print("=" * 70)
    print("All hybrid ESM encoder tests passed")
    print("=" * 70)
