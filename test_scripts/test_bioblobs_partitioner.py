"""
Tests for the modular BioBlobs proposal partitioner.
"""

from pathlib import Path
import sys

import torch
from omegaconf import OmegaConf
from torch_geometric.data import Batch, Data

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from bioblobs.modules.partitioners.bioblobs import BioBlobsPartitioner
from bioblobs_framework import BioBlobsFramework


def _make_batch(input_dim: int = 8) -> Batch:
    data_list = [
        Data(
            node_features=torch.randn(5, input_dim),
            x=torch.tensor(
                [
                    [0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [2.0, 0.0, 0.0],
                    [6.0, 0.0, 0.0],
                    [9.0, 0.0, 0.0],
                ]
            ),
            mask=torch.tensor([True, True, True, True, False]),
            y=torch.tensor(0),
        ),
        Data(
            node_features=torch.randn(4, input_dim),
            x=torch.tensor(
                [
                    [0.0, 1.0, 0.0],
                    [1.2, 1.0, 0.0],
                    [3.5, 1.0, 0.0],
                    [7.0, 1.0, 0.0],
                ]
            ),
            mask=torch.tensor([True, True, True, True]),
            y=torch.tensor(1),
        ),
    ]
    batch = Batch.from_data_list(data_list)
    batch.node_features.requires_grad_()
    return batch


def test_bioblobs_partitioner_forward_and_gradients():
    batch = _make_batch()
    partitioner = BioBlobsPartitioner(
        input_dim=8,
        num_blobs_per_protein=3,
        seed_radius=1.5,
        emit_interpretability=True,
    )

    assert partitioner.get_required_features() == ["node_features", "batch", "x"]

    batch = partitioner(batch)

    assert batch.blob_features.shape == (6, 8)
    assert batch.blob_batch.tolist() == [0, 0, 0, 1, 1, 1]
    assert batch.blob_seed_valid.shape == (6,)
    assert batch.blob_seed_valid_per_graph.shape == (2, 3)
    assert batch.seed_indices_per_graph.shape == (2, 3)
    assert batch.blob_memberships_soft.shape[:2] == (2, 3)
    assert torch.isfinite(batch.partitioner_loss)
    assert "blob_avg_mass" in batch.partitioner_metrics

    payload = batch.partitioner_interpretability
    assert payload["assignment_type"] == "soft"
    assert payload["num_blobs_per_graph"].tolist() == [3, 3]
    assert "cluster_presence_per_graph" not in payload
    assert payload["seed_indices_per_graph"].shape == (2, 3)
    assert payload["valid_node_local_indices_per_graph"][0].tolist() == [0, 1, 2, 3]

    for graph_idx in range(2):
        valid_seed_idx = batch.seed_indices_per_graph[graph_idx]
        valid_seed_idx = valid_seed_idx[valid_seed_idx >= 0]
        assert valid_seed_idx.unique().numel() == valid_seed_idx.numel()

    loss = batch.blob_features.sum() + batch.partitioner_loss
    loss.backward()
    assert batch.node_features.grad is not None


def test_bioblobs_partitioner_respects_locality_and_mask():
    batch = _make_batch()
    partitioner = BioBlobsPartitioner(
        input_dim=8,
        num_blobs_per_protein=2,
        seed_radius=1.1,
    )

    batch = partitioner(batch)
    assignments = batch.blob_memberships_soft.detach()
    batch_size, num_blobs_per_protein, max_nodes = assignments.shape

    dense_x = torch.zeros(batch_size, max_nodes, 3)
    dense_mask = torch.zeros(batch_size, max_nodes, dtype=torch.bool)
    for graph_idx, data in enumerate(batch.to_data_list()):
        dense_x[graph_idx, : data.x.size(0)] = data.x
        dense_mask[graph_idx, : data.mask.size(0)] = data.mask

    for graph_idx in range(batch_size):
        for slot_idx in range(num_blobs_per_protein):
            seed_idx = batch.seed_indices_per_graph[graph_idx, slot_idx].item()
            if seed_idx < 0:
                continue
            seed_coord = dense_x[graph_idx, seed_idx]
            distances = torch.norm(dense_x[graph_idx] - seed_coord, dim=-1)
            outside_radius = distances > 1.1
            assert torch.all(assignments[graph_idx, slot_idx, outside_radius] == 0)
            masked_nodes = ~dense_mask[graph_idx]
            assert torch.all(assignments[graph_idx, slot_idx, masked_nodes] == 0)
            assert assignments[graph_idx, slot_idx, seed_idx] > 0


def test_bioblobs_framework_mil_integration():
    cfg = OmegaConf.create(
        {
            "encoders": {
                "name": "esm2_static",
                "_target_": (
                    "bioblobs.modules.encoders.precomputed_encoder."
                    "PrecomputedNodeFeatureEncoder"
                ),
                "model_name": "facebook/esm2_t6_8M_UR50D",
                "output_dim": 8,
            },
            "partitioners": {
                "_target_": (
                    "bioblobs.modules.partitioners.bioblobs.BioBlobsPartitioner"
                ),
                "enabled": True,
                "pooling": "mean",
                "num_blobs_per_protein": 3,
                "seed_radius": 2.0,
                "emit_interpretability": True,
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

    framework = BioBlobsFramework(cfg, num_classes=2)
    batch = _make_batch()
    logits, extra = framework(batch)

    assert logits.shape == (2, 2)
    assert "attention_weights" in extra
    assert "partitioner_info" in extra
    assert "partitioner_loss" in extra
    assert "partitioner_metrics" in extra
    assert extra["partitioner_info"]["num_blobs_per_protein"] == [3, 3]
    assert "blob_seed_valid_per_graph" in extra["partitioner_info"]


if __name__ == "__main__":
    test_bioblobs_partitioner_forward_and_gradients()
    test_bioblobs_partitioner_respects_locality_and_mask()
    test_bioblobs_framework_mil_integration()
    print("BioBlobs partitioner tests passed.")
