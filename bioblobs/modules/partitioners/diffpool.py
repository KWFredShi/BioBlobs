"""
DiffPool Partitioner

Single-stage differentiable pooling module that learns soft node-to-cluster
assignments from encoded node features and graph topology.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv
from torch_geometric.utils import (
    add_self_loops,
    remove_self_loops,
    subgraph,
    to_dense_adj,
)

from .base import BasePartitioner


class DiffPoolPartitioner(BasePartitioner):
    """Learn soft cluster assignments and pool node features per graph."""

    def __init__(
        self,
        input_dim: int,
        max_clusters: int = 32,
        hidden_dim: int = 128,
        temperature: float = 1.0,
        pooling: str = "mean",
        entropy_weight: float = 0.1,
        link_weight: float = 1.0,
        eps: float = 1e-8,
        emit_interpretability: bool = False,
        **kwargs,
    ):
        super().__init__(
            pooling=pooling, emit_interpretability=emit_interpretability
        )

        if pooling not in {"mean", "sum"}:
            raise ValueError(
                f"DiffPoolPartitioner only supports 'mean' or 'sum' pooling, got {pooling!r}"
            )

        self.input_dim = input_dim
        self.max_clusters = max_clusters
        self.hidden_dim = hidden_dim
        self.temperature = temperature
        self.entropy_weight = entropy_weight
        self.link_weight = link_weight
        self.eps = eps

        self.assign_conv1 = SAGEConv(input_dim, hidden_dim)
        self.assign_conv2 = SAGEConv(hidden_dim, hidden_dim)
        self.assign_proj = nn.Linear(hidden_dim, max_clusters)

    def get_required_features(self):
        return ["node_features", "batch", "edge_index"]

    def forward(self, batch_data):
        self._validate_inputs(batch_data)
        self._clear_interpretability_payload(batch_data)

        x = batch_data.node_features
        batch = batch_data.batch
        edge_index = batch_data.edge_index
        mask = getattr(batch_data, "mask", None)

        batch_size = int(batch.max().item()) + 1
        cluster_features_all = []
        cluster_batch_all = []
        num_clusters_per_graph = []
        entropy_losses = []
        link_losses = []
        assignment_confidences = []
        valid_node_local_indices_per_graph = []
        assignment_matrices_per_graph = []

        for gid in range(batch_size):
            graph_node_idx = (batch == gid).nonzero(as_tuple=True)[0]
            local_node_idx = torch.arange(
                graph_node_idx.numel(),
                device=batch.device,
                dtype=torch.long,
            )
            if mask is not None:
                graph_mask = mask[graph_node_idx].bool()
                node_idx = graph_node_idx[graph_mask]
                local_node_idx = local_node_idx[graph_mask]
            else:
                node_idx = graph_node_idx

            if node_idx.numel() == 0:
                cluster_features_all.append(x.new_zeros((1, x.size(-1))))
                cluster_batch_all.append(
                    torch.full((1,), gid, dtype=torch.long, device=batch.device)
                )
                num_clusters_per_graph.append(1)
                valid_node_local_indices_per_graph.append(local_node_idx)
                assignment_matrices_per_graph.append(x.new_zeros((0, 1)))
                continue

            x_g = x[node_idx]
            raw_local_edge_index, _ = subgraph(
                node_idx,
                edge_index,
                relabel_nodes=True,
                num_nodes=x.size(0),
            )
            local_edge_index = remove_self_loops(raw_local_edge_index)[0]
            mp_edge_index = add_self_loops(
                local_edge_index, num_nodes=x_g.size(0)
            )[0]

            hidden = F.relu(self.assign_conv1(x_g, mp_edge_index))
            hidden = F.relu(self.assign_conv2(hidden, mp_edge_index))

            num_nodes = x_g.size(0)
            num_clusters = min(self.max_clusters, max(1, num_nodes))
            logits = self.assign_proj(hidden)[:, :num_clusters]
            s = torch.softmax(logits / max(self.temperature, self.eps), dim=-1)

            cluster_mass = s.sum(dim=0).clamp_min(self.eps)
            x_cluster = s.transpose(0, 1) @ x_g
            if self.pooling == "mean":
                x_cluster = x_cluster / cluster_mass.unsqueeze(-1)

            cluster_features_all.append(x_cluster)
            cluster_batch_all.append(
                torch.full(
                    (num_clusters,),
                    gid,
                    dtype=torch.long,
                    device=batch.device,
                )
            )
            num_clusters_per_graph.append(num_clusters)
            assignment_confidences.append(s.max(dim=-1).values.mean())
            valid_node_local_indices_per_graph.append(local_node_idx)
            assignment_matrices_per_graph.append(s)

            entropy = -(s * (s + self.eps).log()).sum(dim=-1).mean()
            entropy_losses.append(entropy)

            adjacency = to_dense_adj(
                local_edge_index, max_num_nodes=num_nodes
            )[0].to(x_g.dtype)
            adjacency = torch.maximum(adjacency, adjacency.transpose(0, 1))
            adjacency = adjacency.clamp_(0.0, 1.0)
            reconstructed = s @ s.transpose(0, 1)
            norm = float(max(num_nodes * num_nodes, 1))
            link_losses.append(torch.norm(adjacency - reconstructed, p="fro") / norm)

        batch_data.cluster_features = torch.cat(cluster_features_all, dim=0)
        batch_data.cluster_batch = torch.cat(cluster_batch_all, dim=0)

        if entropy_losses:
            batch_data.diffpool_entropy_loss = torch.stack(entropy_losses).mean()
            batch_data.diffpool_link_loss = torch.stack(link_losses).mean()
            batch_data.diffpool_avg_assignment_confidence = torch.stack(
                assignment_confidences
            ).mean()
        else:
            zero = x.new_zeros(())
            batch_data.diffpool_entropy_loss = zero
            batch_data.diffpool_link_loss = zero
            batch_data.diffpool_avg_assignment_confidence = zero

        batch_data.diffpool_loss = (
            self.entropy_weight * batch_data.diffpool_entropy_loss
            + self.link_weight * batch_data.diffpool_link_loss
        )
        batch_data.partitioner_loss = batch_data.diffpool_loss
        batch_data.partitioner_metrics = {
            "diffpool_entropy_loss": batch_data.diffpool_entropy_loss,
            "diffpool_link_loss": batch_data.diffpool_link_loss,
            "diffpool_avg_clusters": (
                torch.tensor(
                    num_clusters_per_graph,
                    device=batch.device,
                    dtype=torch.float32,
                ).mean()
            ),
            "diffpool_avg_assignment_confidence": (
                batch_data.diffpool_avg_assignment_confidence
            ),
        }
        batch_data.diffpool_num_clusters_per_graph = torch.tensor(
            num_clusters_per_graph, device=batch.device, dtype=torch.long
        )
        self._set_interpretability_payload(
            batch_data=batch_data,
            assignment_type="soft",
            num_clusters_per_graph=batch_data.diffpool_num_clusters_per_graph,
            valid_node_local_indices_per_graph=valid_node_local_indices_per_graph,
            assignment_matrices_per_graph=assignment_matrices_per_graph,
        )

        return batch_data
