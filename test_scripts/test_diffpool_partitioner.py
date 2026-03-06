"""
Standalone tests for the DiffPool partitioner integration.
"""

from unittest.mock import patch
from pathlib import Path
import sys

import torch
from omegaconf import OmegaConf
from torch_geometric.data import Batch, Data

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from bioblobs.datasets.proteinshake_dataset import load_or_generate_partitions
from bioblobs.modules.partitioners.diffpool import DiffPoolPartitioner


def _make_chain_edge_index(num_nodes: int) -> torch.Tensor:
    if num_nodes <= 1:
        return torch.empty((2, 0), dtype=torch.long)

    edges = []
    for idx in range(num_nodes - 1):
        edges.append([idx, idx + 1])
        edges.append([idx + 1, idx])
    return torch.tensor(edges, dtype=torch.long).t().contiguous()


def _make_batch(input_dim: int = 16) -> Batch:
    data_list = [
        Data(
            node_features=torch.randn(5, input_dim),
            edge_index=_make_chain_edge_index(5),
            mask=torch.tensor([True, True, True, True, True]),
        ),
        Data(
            node_features=torch.randn(4, input_dim),
            edge_index=_make_chain_edge_index(4),
            mask=torch.tensor([True, False, True, False]),
        ),
        Data(
            node_features=torch.randn(3, input_dim),
            edge_index=torch.empty((2, 0), dtype=torch.long),
            mask=torch.tensor([True, True, True]),
        ),
    ]
    batch = Batch.from_data_list(data_list)
    batch.node_features.requires_grad_()
    return batch


def test_diffpool_partitioner_forward():
    batch = _make_batch()
    partitioner = DiffPoolPartitioner(
        input_dim=16, max_clusters=4, hidden_dim=8, pooling="mean"
    )

    assert partitioner.get_required_features() == [
        "node_features",
        "batch",
        "edge_index",
    ]

    batch = partitioner(batch)

    assert batch.cluster_features.ndim == 2
    assert batch.cluster_batch.ndim == 1
    assert batch.cluster_features.shape[1] == 16
    assert batch.cluster_batch.min().item() == 0
    assert batch.cluster_batch.max().item() == 2
    assert torch.isfinite(batch.diffpool_entropy_loss)
    assert torch.isfinite(batch.diffpool_link_loss)
    assert torch.isfinite(batch.diffpool_loss)
    assert batch.diffpool_num_clusters_per_graph.tolist() == [4, 2, 3]

    loss = batch.cluster_features.sum() + batch.diffpool_loss
    loss.backward()
    assert batch.node_features.grad is not None


def test_diffpool_rejects_max_pooling():
    try:
        DiffPoolPartitioner(input_dim=8, pooling="max")
    except ValueError:
        return
    raise AssertionError("Expected DiffPoolPartitioner to reject max pooling")


def test_diffpool_interpretability_payload():
    batch = _make_batch()
    partitioner = DiffPoolPartitioner(
        input_dim=16,
        max_clusters=4,
        hidden_dim=8,
        pooling="mean",
        emit_interpretability=True,
    )

    batch = partitioner(batch)
    payload = batch.partitioner_interpretability

    assert payload["assignment_type"] == "soft"
    assert payload["num_clusters_per_graph"].tolist() == [4, 2, 3]
    assert payload["cluster_feature_offsets"].tolist() == [0, 4, 6, 9]

    valid_node_indices = payload["valid_node_local_indices_per_graph"]
    assignment_matrices = payload["assignment_matrices_per_graph"]

    assert len(valid_node_indices) == 3
    assert len(assignment_matrices) == 3

    assert valid_node_indices[0].tolist() == [0, 1, 2, 3, 4]
    assert valid_node_indices[1].tolist() == [0, 2]
    assert valid_node_indices[2].tolist() == [0, 1, 2]

    for graph_idx, (node_idx, assignment) in enumerate(
        zip(valid_node_indices, assignment_matrices)
    ):
        expected_clusters = payload["num_clusters_per_graph"][graph_idx].item()
        assert assignment.shape == (node_idx.numel(), expected_clusters)
        if assignment.numel() > 0:
            assert torch.allclose(
                assignment.sum(dim=-1),
                torch.ones(node_idx.numel(), device=assignment.device),
                atol=1e-6,
            )


def test_learned_partitioner_skips_precomputed_partitions():
    cfg = OmegaConf.create(
        {
            "datasets": {"data_dir": ".", "dataset_name": "ec", "split": "structure"},
            "partitioners": {
                "enabled": True,
                "requires_precomputed_partitions": False,
            },
        }
    )

    with patch(
        "bioblobs.datasets.proteinshake_dataset.get_partition_cache_path",
        side_effect=AssertionError("should not request cache path"),
    ):
        partitions = load_or_generate_partitions(cfg, {"train": []}, "train")

    assert partitions is None


if __name__ == "__main__":
    test_diffpool_partitioner_forward()
    test_diffpool_rejects_max_pooling()
    test_diffpool_interpretability_payload()
    test_learned_partitioner_skips_precomputed_partitions()
    print("DiffPool partitioner tests passed.")
