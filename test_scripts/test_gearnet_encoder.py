"""
Minimal GearNet validation script.

Checks:
1. GearNet featurization output structure and dimensions.
2. Sequential relation edges for offsets {-2, -1, +1, +2}.
3. GearNet base forward pass + required-feature validation.
4. GearNet-Edge forward pass + line-graph construction sanity.
5. EC dataset test-mode integration using real ProteinShake data (if present).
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
from bioblobs.modules.encoders.gearnet_encoder import (
    GearNetEncoder,
    GearNetEdgeEncoder,
    _build_line_graph,
)


def _toy_protein():
    seq = "ACDEX"
    num_nodes = len(seq)
    coords = torch.zeros((num_nodes, 4, 3), dtype=torch.float32)
    for i in range(num_nodes):
        coords[i, 0] = torch.tensor([float(i), 0.0, 0.0])  # N
        coords[i, 1] = torch.tensor([float(i), 0.0, 0.0])  # CA
        coords[i, 2] = torch.tensor([float(i), 1.0, 0.0])  # C
        coords[i, 3] = torch.tensor([float(i), 0.0, 1.0])  # O

    return {
        "name": "toy_protein",
        "seq": seq,
        "coords": coords.tolist(),
        "label": 1,
        "resnum": list(range(1, num_nodes + 1)),
    }


def _synthetic_graph(num_nodes: int):
    node_tokens = torch.randint(0, 21, (num_nodes,), dtype=torch.long)
    node_feat = F.one_hot(node_tokens, num_classes=21).float()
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
        node_feat=node_feat,
        edge_index=edge_index,
        edge_feat=edge_feat,
        edge_type=edge_type,
        x=x,
    )


def test_gearnet_featurization():
    cfg = OmegaConf.create({
        "datasets": {
            "edge_types": "knn_2",
            "device": "cpu",
        },
        "encoders": {
            "name": "gearnet",
            "_target_": "bioblobs.modules.encoders.gearnet_encoder.GearNetEncoder",
        },
    })
    featurizer = build_featurizer(cfg)
    dataset = ProteinClassificationDataset([_toy_protein()], num_classes=2, featurizer=featurizer)
    data = dataset[0]

    required_keys = [
        "x",
        "seq",
        "node_feat",
        "edge_index",
        "edge_feat",
        "edge_type",
        "mask",
        "y",
        "name",
        "resnum",
    ]
    for key in required_keys:
        assert hasattr(data, key), f"Missing key in featurized data: {key}"

    assert data.node_feat.shape == (5, 21), f"Unexpected node_feat shape: {data.node_feat.shape}"
    assert data.edge_feat.shape[1] == 59, f"Unexpected edge_feat dim: {data.edge_feat.shape}"
    assert set(data.edge_type.tolist()).issubset({0, 1, 2, 3, 4}), "Invalid edge_type values"
    assert torch.isfinite(data.node_feat).all(), "node_feat contains NaN/Inf"
    assert torch.isfinite(data.edge_feat).all(), "edge_feat contains NaN/Inf"

    # Sequential relation mapping for N=5.
    expected_rel = {
        (2, 0): 0,
        (3, 1): 0,
        (4, 2): 0,
        (1, 0): 1,
        (2, 1): 1,
        (3, 2): 1,
        (4, 3): 1,
        (0, 1): 2,
        (1, 2): 2,
        (2, 3): 2,
        (3, 4): 2,
        (0, 2): 3,
        (1, 3): 3,
        (2, 4): 3,
    }

    seq_edges = {}
    for e_idx in range(data.edge_index.size(1)):
        rel = int(data.edge_type[e_idx].item())
        if rel >= 4:
            continue
        src = int(data.edge_index[0, e_idx].item())
        dst = int(data.edge_index[1, e_idx].item())
        seq_edges[(src, dst)] = rel

    assert len(seq_edges) == len(expected_rel), (
        f"Unexpected number of sequential edges: {len(seq_edges)} vs {len(expected_rel)}"
    )
    for edge, rel in expected_rel.items():
        assert edge in seq_edges, f"Missing expected sequential edge {edge}"
        assert seq_edges[edge] == rel, f"Wrong relation type for {edge}: {seq_edges[edge]} vs {rel}"

    print("✓ Featurization checks passed")


def test_gearnet_forward():
    batch = Batch.from_data_list([_synthetic_graph(6), _synthetic_graph(5)])

    base_encoder = GearNetEncoder(
        node_in_dim=21,
        edge_in_dim=59,
        hidden_dim=32,
        num_layers=2,
        num_relation=5,
        drop_rate=0.1,
        short_cut=True,
    )
    batch_out = base_encoder(batch)
    assert hasattr(batch_out, "node_features"), "Base GearNet did not attach node_features"
    assert batch_out.node_features.shape == (batch.node_feat.size(0), 32), (
        f"Unexpected base node_features shape: {batch_out.node_features.shape}"
    )

    bad_batch = Data(
        node_feat=torch.randn(4, 21),
        edge_index=torch.tensor([[0, 1], [1, 2]], dtype=torch.long),
        edge_type=torch.tensor([0, 1], dtype=torch.long),
        batch=torch.zeros(4, dtype=torch.long),
    )
    try:
        base_encoder(bad_batch)
        raise AssertionError("Expected AttributeError for missing edge_feat")
    except AttributeError:
        pass

    edge_encoder = GearNetEdgeEncoder(
        node_in_dim=21,
        edge_in_dim=59,
        hidden_dim=32,
        num_layers=2,
        num_relation=5,
        num_angle_bin=4,
        drop_rate=0.1,
        short_cut=True,
    )

    batch_edge = Batch.from_data_list([_synthetic_graph(6), _synthetic_graph(7)])
    line_edge_index, angle_bins = _build_line_graph(
        edge_index=batch_edge.edge_index,
        x=batch_edge.x,
        num_angle_bin=4,
    )
    assert line_edge_index is not None and angle_bins is not None, "Line graph unexpectedly empty"
    assert line_edge_index.shape[0] == 2, "Line graph edge index must be [2, L]"
    assert line_edge_index.size(1) > 0, "Line graph must contain edges"
    assert angle_bins.min().item() >= 0 and angle_bins.max().item() <= 3, "Angle bins out of range"

    batch_edge_out = edge_encoder(batch_edge)
    assert hasattr(batch_edge_out, "node_features"), "GearNet-Edge did not attach node_features"
    assert batch_edge_out.node_features.shape == (batch_edge.node_feat.size(0), 32), (
        f"Unexpected edge node_features shape: {batch_edge_out.node_features.shape}"
    )
    assert "x" in edge_encoder.get_required_features(), "GearNet-Edge required features missing x"

    print("✓ Forward checks passed")


def test_build_line_graph_semantics():
    """Verify _build_line_graph structure and angles on a fully-determined geometry.

    Graph: 4 nodes.  Node positions along axes so angles are 90 degrees.
      - edges: 0->1, 0->2, 1->0, 2->0  (bidirectional star centred on 0)
      - Destination 0 receives edges 1->0 (id 2) and 2->0 (id 3).
        These two form the only two line-graph edges.
      - Direction 1->0: pos[0]-pos[1] = (-1,0,0); direction 2->0: pos[0]-pos[2] = (0,-1,0).
        dot = 0  =>  angle = pi/2  =>  bin = floor(0.5 * num_bins) with num_bins=4 => bin 2.
    """
    x = torch.tensor([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
    edge_index = torch.tensor([[0, 0, 1, 2], [1, 2, 0, 0]], dtype=torch.long)

    lei, ab = _build_line_graph(edge_index=edge_index, x=x, num_angle_bin=4)

    assert lei is not None and ab is not None, "Expected non-empty line graph"
    assert lei.shape == (2, 2), f"Expected 2 line edges, got {lei.shape}"

    # Both line edges must connect the two edges arriving at node 0 (edge ids 2 and 3).
    pairs = set(map(tuple, lei.t().tolist()))
    assert pairs == {(2, 3), (3, 2)}, f"Unexpected line edge pairs: {pairs}"

    # Both angles should be in bin 2 (angle = pi/2 with num_angle_bin=4).
    assert ab.tolist() == [2, 2], f"Unexpected angle bins: {ab.tolist()}"

    print("✓ Line-graph semantic checks passed")


def test_gearnet_edge_cached_vs_onthefly():
    """GearNetEdgeEncoder must give identical output whether line graph is cached or computed.

    This validates that:
    1. The cached path (line_edge_index / angle_bins on batch_data) is used correctly.
    2. The fallback path produces the same result.
    """
    torch.manual_seed(42)
    encoder = GearNetEdgeEncoder(
        node_in_dim=21,
        edge_in_dim=59,
        hidden_dim=32,
        num_layers=2,
        num_relation=5,
        num_angle_bin=4,
        drop_rate=0.0,   # deterministic
        short_cut=False,
    )
    encoder.eval()

    graphs = [_synthetic_graph(8), _synthetic_graph(6)]
    batch = Batch.from_data_list(graphs)

    # Fallback path: no cached attrs on batch
    with torch.no_grad():
        out_fallback = encoder(batch).node_features.clone()

    # Cached path: attach pre-computed line graph attrs directly.
    # For single-graph or same-device testing we can attach after-the-fact
    # (bypasses ProteinData batching, but covers the encoder read-path).
    lei, ab = _build_line_graph(
        edge_index=batch.edge_index,
        x=batch.x,
        num_angle_bin=4,
    )
    batch.line_edge_index = lei if lei is not None else torch.empty((2, 0), dtype=torch.long)
    batch.angle_bins = ab if ab is not None else torch.empty((0,), dtype=torch.long)

    with torch.no_grad():
        out_cached = encoder(batch).node_features.clone()

    assert torch.allclose(out_fallback, out_cached, atol=1e-6), (
        f"Cached and on-the-fly outputs differ: max diff = {(out_fallback - out_cached).abs().max().item()}"
    )
    print("✓ Cached vs. on-the-fly equivalence check passed")


def test_ec_dataset_test_mode():
    """
    Integration check: run get_dataset() in test_mode with GearNet featurization.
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
                "num_rbf": 16,
                "num_positional_embeddings": 16,
                "device": "cpu",
            },
            "encoders": {
                "name": "gearnet",
                "_target_": "bioblobs.modules.encoders.gearnet_encoder.GearNetEncoder",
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
    for key in ["x", "seq", "node_feat", "edge_index", "edge_feat", "edge_type", "mask", "y"]:
        assert hasattr(sample, key), f"Missing key in EC sample: {key}"

    assert sample.node_feat.shape[1] == 21, f"Unexpected EC node_feat dim: {sample.node_feat.shape}"
    assert sample.edge_feat.shape[1] == 59, f"Unexpected EC edge_feat dim: {sample.edge_feat.shape}"
    assert set(sample.edge_type.tolist()).issubset({0, 1, 2, 3, 4}), "Invalid EC edge_type values"
    assert torch.isfinite(sample.node_feat).all(), "EC node_feat contains NaN/Inf"
    assert torch.isfinite(sample.edge_feat).all(), "EC edge_feat contains NaN/Inf"

    print("✓ EC test_mode dataset checks passed")


if __name__ == "__main__":
    torch.manual_seed(0)
    print("=" * 70)
    print("Running GearNet minimal validation")
    print("=" * 70)
    test_gearnet_featurization()
    test_gearnet_forward()
    test_build_line_graph_semantics()
    test_gearnet_edge_cached_vs_onthefly()
    test_ec_dataset_test_mode()
    print("=" * 70)
    print("✅ GearNet minimal validation passed")
    print("=" * 70)
