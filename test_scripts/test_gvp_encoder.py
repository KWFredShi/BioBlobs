"""
Minimal GVP validation script.

Checks:
1. GVP featurization output structure and dimensions.
2. GVP_encoder forward pass + required-feature validation.
3. seq_in=True path (sequence embeddings concatenated to node scalars).
4. EC dataset test-mode integration using real ProteinShake data (if present).
"""

from pathlib import Path
import sys

import torch
import torch.nn.functional as F
from torch_geometric.data import Data, Batch
from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from bioblobs.datasets import get_dataset
from bioblobs.datasets.proteinshake_dataset import ProteinClassificationDataset
from bioblobs.datasets.featurizers import build_featurizer
from bioblobs.modules.encoders.gvp_encoder import GVP_encoder


def _toy_protein():
    seq = "ACDEX"
    num_nodes = len(seq)
    coords = torch.zeros((num_nodes, 4, 3), dtype=torch.float32)
    for i in range(num_nodes):
        coords[i, 0] = torch.tensor([float(i),       0.0, 0.0])  # N
        coords[i, 1] = torch.tensor([float(i),       0.0, 0.0])  # CA
        coords[i, 2] = torch.tensor([float(i),       1.0, 0.0])  # C
        coords[i, 3] = torch.tensor([float(i),       0.0, 1.0])  # O

    return {
        "name": "toy_protein",
        "seq": seq,
        "coords": coords.tolist(),
        "label": 1,
        "resnum": list(range(1, num_nodes + 1)),
    }


def _synthetic_gvp_graph(num_nodes: int, num_rbf: int = 16, num_pos: int = 16):
    """Build a synthetic PyG Data object with GVP-style features."""
    node_s = torch.randn(num_nodes, 6)        # dihedrals: 6 scalar channels
    node_v = torch.randn(num_nodes, 3, 3)     # orientations(2) + sidechain(1) = 3 vectors

    edges = []
    for i in range(num_nodes - 1):
        edges.append([i, i + 1])
        edges.append([i + 1, i])
    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    num_edges = edge_index.size(1)

    edge_s = torch.randn(num_edges, num_rbf + num_pos)  # rbf + positional = 32
    edge_v = torch.randn(num_edges, 1, 3)               # normalised displacement

    seq = torch.randint(0, 21, (num_nodes,), dtype=torch.long)

    return Data(
        node_s=node_s,
        node_v=node_v,
        edge_index=edge_index,
        edge_s=edge_s,
        edge_v=edge_v,
        seq=seq,
    )


def test_gvp_featurization():
    cfg = OmegaConf.create({
        "datasets": {
            "edge_types": "knn_2",
            "device": "cpu",
        },
        "encoders": {
            "name": "gvp",
            "_target_": "bioblobs.modules.encoders.gvp_encoder.GVP_encoder",
            "num_rbf": 16,
            "num_positional_embeddings": 16,
            "edge_in_dim": [32, 1],
        },
    })
    featurizer = build_featurizer(cfg)
    dataset = ProteinClassificationDataset([_toy_protein()], num_classes=2, featurizer=featurizer)
    data = dataset[0]

    required_keys = [
        "x", "seq", "node_s", "node_v", "edge_s", "edge_v",
        "edge_index", "mask", "y", "name", "resnum",
    ]
    for key in required_keys:
        assert hasattr(data, key), f"Missing key in featurized data: {key}"

    N = 5  # toy protein has 5 residues

    # node_s: dihedrals — [N, 6] (cos+sin of 3 backbone torsion angles)
    assert data.node_s.shape == (N, 6), f"Unexpected node_s shape: {data.node_s.shape}"
    # node_v: [N, 3, 3] — 2 orientations + 1 sidechain
    assert data.node_v.shape == (N, 3, 3), f"Unexpected node_v shape: {data.node_v.shape}"
    # edge_s: [E, num_rbf + num_pos] = [E, 32]
    assert data.edge_s.shape[1] == 32, f"Unexpected edge_s dim: {data.edge_s.shape}"
    # edge_v: [E, 1, 3]
    assert data.edge_v.shape[1:] == (1, 3), f"Unexpected edge_v shape: {data.edge_v.shape}"

    assert torch.isfinite(data.node_s).all(), "node_s contains NaN/Inf"
    assert torch.isfinite(data.node_v).all(), "node_v contains NaN/Inf"
    assert torch.isfinite(data.edge_s).all(), "edge_s contains NaN/Inf"
    assert torch.isfinite(data.edge_v).all(), "edge_v contains NaN/Inf"

    assert data.y.item() == 1, f"Unexpected label: {data.y}"

    print("✓ Featurization checks passed")


def test_gvp_forward():
    encoder = GVP_encoder(
        node_in_dim=[6, 3],
        node_h_dim=[100, 16],
        edge_in_dim=[32, 1],
        edge_h_dim=[32, 1],
        num_layers=3,
        drop_rate=0.1,
        seq_in=False,
    )
    assert encoder.get_output_dim() == 100, "get_output_dim() should return node_h_dim[0]"
    assert "node_s" in encoder.get_required_features(), "node_s must be a required feature"
    assert "node_v" in encoder.get_required_features(), "node_v must be a required feature"
    assert "edge_s" in encoder.get_required_features(), "edge_s must be a required feature"
    assert "edge_v" in encoder.get_required_features(), "edge_v must be a required feature"

    batch = Batch.from_data_list([_synthetic_gvp_graph(6), _synthetic_gvp_graph(5)])
    out = encoder(batch)
    assert hasattr(out, "node_features"), "GVP_encoder did not attach node_features"
    assert out.node_features.shape == (batch.node_s.size(0), 100), (
        f"Unexpected node_features shape: {out.node_features.shape}"
    )

    # Missing edge_v should raise AttributeError
    bad_batch = Data(
        node_s=torch.randn(4, 6),
        node_v=torch.randn(4, 3, 3),
        edge_index=torch.tensor([[0, 1], [1, 2]], dtype=torch.long),
        edge_s=torch.randn(2, 32),
        # edge_v intentionally omitted
        batch=torch.zeros(4, dtype=torch.long),
    )
    try:
        encoder(bad_batch)
        raise AssertionError("Expected AttributeError for missing edge_v")
    except AttributeError:
        pass

    print("✓ Forward checks passed (seq_in=False)")


def test_gvp_forward_seq_in():
    encoder_seq = GVP_encoder(
        node_in_dim=[6, 3],
        node_h_dim=[64, 8],
        edge_in_dim=[32, 1],
        edge_h_dim=[32, 1],
        num_layers=2,
        drop_rate=0.0,
        seq_in=True,
    )
    assert "seq" in encoder_seq.get_required_features(), "seq must be required when seq_in=True"

    batch = Batch.from_data_list([_synthetic_gvp_graph(6), _synthetic_gvp_graph(5)])
    out = encoder_seq(batch)
    assert hasattr(out, "node_features"), "GVP_encoder (seq_in) did not attach node_features"
    assert out.node_features.shape == (batch.node_s.size(0), 64), (
        f"Unexpected node_features shape with seq_in: {out.node_features.shape}"
    )

    print("✓ Forward checks passed (seq_in=True)")


def test_ec_dataset_test_mode():
    """
    Integration check: run get_dataset() in test_mode with GVP featurization.
    """
    base_path = REPO_ROOT / "data" / "ec_proteinshake"
    required_paths = [
        base_path / "pdb",
        base_path / "random" / "train_split.csv",
        base_path / "labels.csv",
        base_path / "token_maps.json",
    ]
    if not all(p.exists() for p in required_paths):
        print("⚠ Skipping EC dataset test-mode check (local data/ec_proteinshake not found)")
        return

    cfg = OmegaConf.create(
        {
            "datasets": {
                "dataset_name": "ec",
                "split": "random",
                "split_similarity_threshold": 0.7,
                "data_dir": str(REPO_ROOT / "data"),
                "test_mode": True,
                "edge_types": "eps_8",
                "ec_level": 1,
                "preprocessing": {
                    "use_biopandas": True,
                    "min_backbone_completion": 0.95,
                    "num_workers": 1,
                },
                "device": "cpu",
            },
            "encoders": {
                "name": "gvp",
                "_target_": "bioblobs.modules.encoders.gvp_encoder.GVP_encoder",
                "num_rbf": 16,
                "num_positional_embeddings": 16,
                "edge_in_dim": [32, 1],
            },
            "partitioners": {"enabled": False},
        }
    )

    train_ds, val_ds, test_ds, num_classes = get_dataset(cfg)
    assert len(train_ds) > 0 and len(train_ds) <= 10, f"Unexpected train size: {len(train_ds)}"
    assert len(val_ds) > 0 and len(val_ds) <= 10, f"Unexpected val size: {len(val_ds)}"
    assert len(test_ds) > 0 and len(test_ds) <= 10, f"Unexpected test size: {len(test_ds)}"
    assert num_classes > 0, f"Unexpected num_classes: {num_classes}"

    sample = train_ds[0]
    for key in ["x", "seq", "node_s", "node_v", "edge_s", "edge_v", "edge_index", "mask", "y"]:
        assert hasattr(sample, key), f"Missing key in EC sample: {key}"

    assert sample.node_s.shape[1] == 6, f"Unexpected EC node_s dim: {sample.node_s.shape}"
    assert sample.node_v.shape[1:] == (3, 3), f"Unexpected EC node_v shape: {sample.node_v.shape}"
    assert sample.edge_s.shape[1] == 32, f"Unexpected EC edge_s dim: {sample.edge_s.shape}"
    assert sample.edge_v.shape[1:] == (1, 3), f"Unexpected EC edge_v shape: {sample.edge_v.shape}"
    assert torch.isfinite(sample.node_s).all(), "EC node_s contains NaN/Inf"
    assert torch.isfinite(sample.edge_s).all(), "EC edge_s contains NaN/Inf"

    print("✓ EC test_mode dataset checks passed")


if __name__ == "__main__":
    torch.manual_seed(0)
    print("=" * 70)
    print("Running GVP minimal validation")
    print("=" * 70)
    test_gvp_featurization()
    test_gvp_forward()
    test_gvp_forward_seq_in()
    test_ec_dataset_test_mode()
    print("=" * 70)
    print("✅ GVP minimal validation passed")
    print("=" * 70)
