"""
Tests for the standardized partitioner interpretability payload.
"""

from pathlib import Path
import sys

import torch
from torch_geometric.data import Batch, Data

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from bioblobs.modules.partitioners.louvain import LouvainPartitioner
from bioblobs.modules.pipeline_ops import PartitionerOp


def _make_louvain_batch() -> Batch:
    data_list = [
        Data(
            node_features=torch.tensor(
                [[1.0, 0.0], [2.0, 0.0], [0.0, 3.0], [4.0, 4.0]]
            ),
            partition=torch.tensor([0, 1, 1, -1], dtype=torch.long),
        ),
        Data(
            node_features=torch.tensor(
                [[5.0, 1.0], [5.0, 3.0], [9.0, 9.0]]
            ),
            partition=torch.tensor([0, 0, -1], dtype=torch.long),
        ),
    ]
    return Batch.from_data_list(data_list)


def test_louvain_interpretability_payload():
    batch = _make_louvain_batch()
    partitioner = LouvainPartitioner(
        pooling="mean", emit_interpretability=True
    )

    batch = partitioner(batch)
    payload = batch.partitioner_interpretability

    assert payload["assignment_type"] == "hard"
    assert payload["num_clusters_per_graph"].tolist() == [2, 1]
    assert payload["cluster_feature_offsets"].tolist() == [0, 2, 3]

    valid_node_indices = payload["valid_node_local_indices_per_graph"]
    assignment_matrices = payload["assignment_matrices_per_graph"]

    assert valid_node_indices[0].tolist() == [0, 1, 2]
    assert valid_node_indices[1].tolist() == [0, 1]

    assert assignment_matrices[0].shape == (3, 2)
    assert assignment_matrices[1].shape == (2, 1)
    assert torch.equal(
        assignment_matrices[0],
        torch.tensor(
            [[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]],
            device=assignment_matrices[0].device,
        ),
    )
    assert torch.equal(
        assignment_matrices[1],
        torch.tensor([[1.0], [1.0]], device=assignment_matrices[1].device),
    )


def test_partitioner_op_forwards_interpretability_payload():
    batch = _make_louvain_batch()
    op = PartitionerOp(
        LouvainPartitioner(pooling="mean", emit_interpretability=True)
    )

    batch, extra = op(batch, {})
    info = extra["partitioner_info"]

    assert info["num_clusters_per_protein"] == [2, 1]
    assert info["assignment_type"] == "hard"
    assert info["num_clusters_per_graph"].tolist() == [2, 1]
    assert info["cluster_feature_offsets"].tolist() == [0, 2, 3]
    assert len(info["assignment_matrices_per_graph"]) == 2


def test_partitioner_op_skips_interpretability_when_disabled():
    batch = _make_louvain_batch()
    op = PartitionerOp(
        LouvainPartitioner(pooling="mean", emit_interpretability=False)
    )

    batch, extra = op(batch, {})
    info = extra["partitioner_info"]

    assert info["num_clusters_per_protein"] == [2, 1]
    assert "assignment_type" not in info
    assert "assignment_matrices_per_graph" not in info
    assert "valid_node_local_indices_per_graph" not in info


if __name__ == "__main__":
    test_louvain_interpretability_payload()
    test_partitioner_op_forwards_interpretability_payload()
    test_partitioner_op_skips_interpretability_when_disabled()
    print("Partitioner interpretability tests passed.")
