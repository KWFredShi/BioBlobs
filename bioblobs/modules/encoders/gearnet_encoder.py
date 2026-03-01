"""
GearNet encoder variants for protein graph representation learning.

This module provides:
- GearNetEncoder: relation-aware node message passing
- GearNetEdgeEncoder: GearNet with additional line-graph edge updates
"""

from typing import List, Optional, Tuple
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base_encoder import ProteinEncoder


def _build_line_graph(
    edge_index: torch.Tensor,
    x: torch.Tensor,
    num_angle_bin: int,
    eps: float = 1e-7,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """
    Build directed line-graph edges and angle bins from a node-edge graph.

    The line graph connects ordered edge pairs (a -> b) when edge a and edge b
    share the same destination node in the original graph and a != b.

    Args:
        edge_index: [2, E] original graph edges (src, dst).
        x: [N, 3] node coordinates used for edge direction vectors.
        num_angle_bin: Number of relation bins for edge-edge angles in [0, pi].
        eps: Clamp epsilon for acos numerical stability.

    Returns:
        line_edge_index: [2, L] indices into original edge ids, or None when empty.
        angle_bins: [L] long tensor of relation ids in [0, num_angle_bin-1], or None.
    """
    if edge_index.numel() == 0 or edge_index.size(1) == 0:
        return None, None

    device = edge_index.device
    dst = edge_index[1]  # [E]

    # Group incoming edges by destination node.
    sort_perm = torch.argsort(dst)
    dst_sorted = dst[sort_perm]
    _, counts = torch.unique_consecutive(dst_sorted, return_counts=True)

    if counts.numel() == 0:
        return None, None

    max_count = int(counts.max().item())
    if max_count <= 1:
        return None, None

    starts = torch.cumsum(counts, dim=0) - counts  # [G]
    local_idx = torch.arange(max_count, device=device, dtype=torch.long)  # [M]

    # Valid slots per destination group.
    valid = local_idx.unsqueeze(0) < counts.unsqueeze(1)  # [G, M]
    global_sorted_pos = starts.unsqueeze(1) + local_idx.unsqueeze(0)  # [G, M]

    # Ordered pair grid per group.
    src_sorted_pos = global_sorted_pos.unsqueeze(2).expand(-1, -1, max_count)  # [G, M, M]
    dst_sorted_pos = global_sorted_pos.unsqueeze(1).expand(-1, max_count, -1)  # [G, M, M]

    pair_mask = valid.unsqueeze(2) & valid.unsqueeze(1)
    off_diag = local_idx.view(1, -1, 1) != local_idx.view(1, 1, -1)
    pair_mask = pair_mask & off_diag

    if not pair_mask.any():
        return None, None

    line_src = sort_perm[src_sorted_pos[pair_mask]]  # [L]
    line_dst = sort_perm[dst_sorted_pos[pair_mask]]  # [L]
    line_edge_index = torch.stack([line_src, line_dst], dim=0)  # [2, L]

    # Compute edge directions on original graph.
    edge_src = edge_index[0]
    edge_dst = edge_index[1]
    edge_vec = x[edge_dst] - x[edge_src]  # [E, 3]
    edge_dir = F.normalize(edge_vec, p=2, dim=-1, eps=1e-12)
    edge_dir = torch.nan_to_num(edge_dir)

    src_dir = edge_dir[line_src]  # [L, 3]
    dst_dir = edge_dir[line_dst]  # [L, 3]
    dot = torch.sum(src_dir * dst_dir, dim=-1)
    dot = torch.clamp(dot, -1.0 + eps, 1.0 - eps)
    angle = torch.acos(dot)
    angle = torch.nan_to_num(angle, nan=0.0, posinf=math.pi, neginf=0.0)

    angle_bins = torch.floor(angle / math.pi * num_angle_bin).long()
    angle_bins = torch.clamp(angle_bins, 0, num_angle_bin - 1)

    return line_edge_index, angle_bins


class GearNetLayer(nn.Module):
    """Relation-aware node message passing layer used by GearNet."""

    def __init__(
        self,
        hidden_dim: int,
        edge_in_dim: int,
        num_relation: int,
        drop_rate: float,
        use_edge_h: bool = False,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_relation = num_relation
        self.use_edge_h = use_edge_h

        self.rel_linears = nn.ModuleList(
            [nn.Linear(hidden_dim, hidden_dim, bias=False) for _ in range(num_relation)]
        )
        self.edge_linear = nn.Linear(edge_in_dim, hidden_dim)
        self.edge_inject = nn.Linear(hidden_dim, hidden_dim) if use_edge_h else None
        self.self_linear = nn.Linear(hidden_dim, hidden_dim)
        self.batch_norm = nn.BatchNorm1d(hidden_dim)
        self.dropout = nn.Dropout(drop_rate)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_feat: torch.Tensor,
        edge_type: torch.Tensor,
        edge_h: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        src = edge_index[0]
        dst = edge_index[1]
        num_nodes = x.size(0)
        num_edges = edge_index.size(1)

        msg = x.new_zeros((num_edges, self.hidden_dim))
        for rel_id, rel_linear in enumerate(self.rel_linears):
            mask = edge_type == rel_id
            if mask.any():
                msg[mask] = rel_linear(x[src[mask]])

        if self.use_edge_h:
            if edge_h is None:
                raise ValueError("edge_h is required when use_edge_h=True")
            msg = msg + self.edge_inject(edge_h)

        gate = torch.sigmoid(self.edge_linear(edge_feat))
        msg = msg * (1.0 + gate)

        out = x.new_zeros((num_nodes, self.hidden_dim))
        out.scatter_add_(0, dst.unsqueeze(-1).expand(-1, self.hidden_dim), msg)

        out = out + self.self_linear(x)
        out = self.batch_norm(out)
        out = F.relu(out)
        out = self.dropout(out)
        return out


class GearNetEdgeLayer(nn.Module):
    """Line-graph edge update layer for GearNet-Edge."""

    def __init__(self, hidden_dim: int, num_angle_bin: int, drop_rate: float):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_angle_bin = num_angle_bin

        self.angle_linears = nn.ModuleList(
            [nn.Linear(hidden_dim, hidden_dim, bias=False) for _ in range(num_angle_bin)]
        )
        self.edge_self_linear = nn.Linear(hidden_dim, hidden_dim)
        self.edge_batch_norm = nn.BatchNorm1d(hidden_dim)
        self.dropout = nn.Dropout(drop_rate)

    def forward(
        self,
        edge_h: torch.Tensor,
        line_edge_index: torch.Tensor,
        angle_bins: torch.Tensor,
    ) -> torch.Tensor:
        num_edges = edge_h.size(0)
        num_line_edges = line_edge_index.size(1)

        out = edge_h.new_zeros((num_edges, self.hidden_dim))
        if num_line_edges > 0:
            src_line = line_edge_index[0]
            dst_line = line_edge_index[1]

            msg = edge_h.new_zeros((num_line_edges, self.hidden_dim))
            for angle_id, angle_linear in enumerate(self.angle_linears):
                mask = angle_bins == angle_id
                if mask.any():
                    msg[mask] = angle_linear(edge_h[src_line[mask]])

            out.scatter_add_(0, dst_line.unsqueeze(-1).expand(-1, self.hidden_dim), msg)

        out = out + self.edge_self_linear(edge_h)
        out = self.edge_batch_norm(out)
        out = F.relu(out)
        out = self.dropout(out)
        return out


class GearNetEncoder(ProteinEncoder):
    """GearNet-base encoder producing per-node features."""

    def __init__(
        self,
        node_in_dim: int = 21,
        edge_in_dim: int = 59,
        hidden_dim: int = 512,
        num_layers: int = 6,
        num_relation: int = 5,
        drop_rate: float = 0.1,
        short_cut: bool = True,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.short_cut = short_cut

        self.node_input = nn.Linear(node_in_dim, hidden_dim)
        self.layers = nn.ModuleList(
            [
                GearNetLayer(
                    hidden_dim=hidden_dim,
                    edge_in_dim=edge_in_dim,
                    num_relation=num_relation,
                    drop_rate=drop_rate,
                    use_edge_h=False,
                )
                for _ in range(num_layers)
            ]
        )
        self.output_drop = nn.Dropout(drop_rate)

    def get_required_features(self) -> List[str]:
        return ["node_feat", "edge_index", "edge_feat", "edge_type", "batch"]

    def forward(self, batch_data):
        self._validate_batch_data(batch_data)

        x = F.relu(self.node_input(batch_data.node_feat))
        edge_index = batch_data.edge_index
        edge_feat = batch_data.edge_feat
        edge_type = batch_data.edge_type.long()

        for layer in self.layers:
            h = layer(x, edge_index, edge_feat, edge_type)
            x = x + h if self.short_cut else h

        batch_data.node_features = self.output_drop(x)
        return batch_data

    def get_output_dim(self) -> int:
        return self.hidden_dim


class GearNetEdgeEncoder(ProteinEncoder):
    """GearNet-Edge encoder with line-graph edge updates."""

    def __init__(
        self,
        node_in_dim: int = 21,
        edge_in_dim: int = 59,
        hidden_dim: int = 512,
        num_layers: int = 6,
        num_relation: int = 5,
        num_angle_bin: int = 8,
        drop_rate: float = 0.1,
        short_cut: bool = True,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_angle_bin = num_angle_bin
        self.short_cut = short_cut

        self.node_input = nn.Linear(node_in_dim, hidden_dim)
        self.edge_input_proj = nn.Linear(edge_in_dim, hidden_dim)
        self.edge_layers = nn.ModuleList(
            [GearNetEdgeLayer(hidden_dim, num_angle_bin, drop_rate) for _ in range(num_layers)]
        )
        self.node_layers = nn.ModuleList(
            [
                GearNetLayer(
                    hidden_dim=hidden_dim,
                    edge_in_dim=edge_in_dim,
                    num_relation=num_relation,
                    drop_rate=drop_rate,
                    use_edge_h=True,
                )
                for _ in range(num_layers)
            ]
        )
        self.output_drop = nn.Dropout(drop_rate)

    def get_required_features(self) -> List[str]:
        return ["node_feat", "edge_index", "edge_feat", "edge_type", "x", "batch"]

    def forward(self, batch_data):
        self._validate_batch_data(batch_data)

        node_feat = batch_data.node_feat
        edge_index = batch_data.edge_index
        edge_feat = batch_data.edge_feat
        edge_type = batch_data.edge_type.long()
        x_coord = batch_data.x

        x = F.relu(self.node_input(node_feat))
        edge_h = F.relu(self.edge_input_proj(edge_feat))

        line_edge_index, angle_bins = _build_line_graph(
            edge_index=edge_index,
            x=x_coord,
            num_angle_bin=self.num_angle_bin,
        )

        for layer_idx in range(self.num_layers):
            if line_edge_index is not None and line_edge_index.numel() > 0:
                edge_h = self.edge_layers[layer_idx](edge_h, line_edge_index, angle_bins)

            h = self.node_layers[layer_idx](
                x=x,
                edge_index=edge_index,
                edge_feat=edge_feat,
                edge_type=edge_type,
                edge_h=edge_h,
            )
            x = x + h if self.short_cut else h

        batch_data.node_features = self.output_drop(x)
        return batch_data

    def get_output_dim(self) -> int:
        return self.hidden_dim
