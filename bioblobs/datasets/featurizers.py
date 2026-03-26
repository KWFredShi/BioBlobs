"""Featurizer strategy pattern for encoder-agnostic protein dataset.

Each featurizer converts a raw protein dict into a torch_geometric.data.Data
object.  Adding support for a new encoder only requires adding a new
``BaseFeaturizer`` subclass and registering it in ``FEATURIZER_REGISTRY``.
"""

import math
from abc import ABC, abstractmethod
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
import torch_cluster
import torch_geometric.data

from ..features import _normalize, _rbf
from ..modules.encoders.config import resolve_encoder_name

# ---------------------------------------------------------------------------
# Custom Data subclass for correct PyG batching of line-graph attributes
# ---------------------------------------------------------------------------

class ProteinData(torch_geometric.data.Data):
    """torch_geometric Data with correct batching for line_edge_index.

    PyG's default __inc__ increments any ``*_index`` attribute by num_nodes.
    line_edge_index indexes into the *edge* space, so it must be incremented
    by num_edges instead.
    """

    def __inc__(self, key, value, *args, **kwargs):
        if key == "line_edge_index":
            return self.num_edges
        return super().__inc__(key, value, *args, **kwargs)

    def __cat_dim__(self, key, value, *args, **kwargs):
        if key == "line_edge_index":
            return -1  # concatenate along columns, same as edge_index
        return super().__cat_dim__(key, value, *args, **kwargs)


# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------

LETTER_TO_NUM = {
    "C": 4,
    "D": 3,
    "S": 15,
    "Q": 5,
    "K": 11,
    "I": 9,
    "P": 14,
    "T": 16,
    "F": 13,
    "A": 0,
    "G": 7,
    "H": 8,
    "E": 6,
    "L": 10,
    "R": 1,
    "W": 17,
    "V": 19,
    "N": 2,
    "Y": 18,
    "M": 12,
    "X": 20,  # Unknown amino acid
}

NUM_AMINO_ACIDS = 21  # 20 standard amino acids + X for unknown


# ---------------------------------------------------------------------------
# Shared helper
# ---------------------------------------------------------------------------

def _label_to_tensor(label, *, device: str):
    """Convert scalar or dense multi-label targets to the appropriate tensor dtype."""
    if isinstance(label, np.ndarray):
        if label.ndim == 0:
            return torch.tensor(label.item(), dtype=torch.long, device=device)
        return torch.tensor(label.tolist(), dtype=torch.float32, device=device)

    if isinstance(label, (list, tuple)):
        return torch.tensor(label, dtype=torch.float32, device=device)

    return torch.tensor(label, dtype=torch.long, device=device)


def _attach_optional_fields(data, protein: dict, *, device: str) -> None:
    """Pass through task-specific metadata that downstream code may inspect."""
    passthrough_fields = (
        "sample_id",
        "protein_uid",
        "interpro_id",
        "source_interpro_label",
        "fragment_start",
        "fragment_end",
        "source_split",
        "target",
        "split_strategy",
    )

    for field_name in passthrough_fields:
        if field_name in protein:
            setattr(data, field_name, protein[field_name])

    residue_target = protein.get("residue_target")
    if residue_target is not None:
        data.residue_target = torch.tensor(
            residue_target,
            dtype=torch.float32,
            device=device,
        )

def _parse_edge_types(edge_types: str) -> tuple:
    """Parse an edge_types string (e.g. 'knn_30') into (method, value)."""
    parts = edge_types.split("_")
    if len(parts) != 2:
        raise ValueError(
            f"Invalid edge_types format: {edge_types}. "
            "Expected format: 'method_value' (e.g., 'knn_30', 'eps_16')"
        )
    method, value_str = parts
    if method not in ("knn", "eps"):
        raise ValueError(f"Invalid edge method: {method}. Must be 'knn' or 'eps'")
    try:
        value = int(value_str)
    except ValueError:
        raise ValueError(f"Invalid edge value: {value_str}. Must be an integer")
    return method, value


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------

class BaseFeaturizer(ABC):
    """Abstract featurizer: converts a protein dict to a PyG Data object."""

    @abstractmethod
    def featurize(self, protein: dict) -> torch_geometric.data.Data:
        """Featurize a single protein dict."""
        ...

    @classmethod
    @abstractmethod
    def from_config(cls, ds_cfg, enc_cfg=None) -> "BaseFeaturizer":
        """Construct featurizer from dataset config (and optional encoder config)."""
        ...


# ---------------------------------------------------------------------------
# GVP featurizer
# ---------------------------------------------------------------------------

class GVPFeaturizer(BaseFeaturizer):
    """Featurizer for GVP-GNN: produces scalar/vector node and edge features."""

    def __init__(self, edge_method, edge_value, num_rbf, num_positional_embeddings, device):
        self.edge_method = edge_method
        self.edge_value = edge_value
        self.num_rbf = num_rbf
        self.num_positional_embeddings = num_positional_embeddings
        self.device = device

    @classmethod
    def from_config(cls, ds_cfg, enc_cfg=None) -> "GVPFeaturizer":
        edge_types = ds_cfg.get("edge_types", "knn_30") if hasattr(ds_cfg, "get") else getattr(ds_cfg, "edge_types", "knn_30")
        edge_method, edge_value = _parse_edge_types(edge_types)
        device = ds_cfg.get("device", "cpu") if hasattr(ds_cfg, "get") else getattr(ds_cfg, "device", "cpu")

        if enc_cfg is not None and hasattr(enc_cfg, "get"):
            num_rbf = enc_cfg.get("num_rbf", 16)
            num_pos = enc_cfg.get("num_positional_embeddings", 16)
        elif enc_cfg is not None:
            num_rbf = getattr(enc_cfg, "num_rbf", 16)
            num_pos = getattr(enc_cfg, "num_positional_embeddings", 16)
        else:
            num_rbf = 16
            num_pos = 16

        # Consistency assertion: edge_in_dim[0] must equal num_rbf + num_pos
        if enc_cfg is not None and hasattr(enc_cfg, "edge_in_dim"):
            expected = num_rbf + num_pos
            actual = enc_cfg.edge_in_dim[0]
            assert actual == expected, (
                f"GVP config mismatch: edge_in_dim[0]={actual} in conf/encoders/gvp.yaml "
                f"!= num_rbf({num_rbf}) + num_positional_embeddings({num_pos})={expected}. "
                f"Update edge_in_dim[0] in conf/encoders/gvp.yaml to match."
            )

        return cls(edge_method, edge_value, num_rbf, num_pos, device)

    # ------------------------------------------------------------------
    # Private helpers (moved verbatim from ProteinClassificationDataset)
    # ------------------------------------------------------------------

    def _dihedrals(self, X, eps=1e-7):
        X = torch.reshape(X[:, :3], [3 * X.shape[0], 3])
        dX = X[1:] - X[:-1]
        U = _normalize(dX, dim=-1)
        u_2 = U[:-2]
        u_1 = U[1:-1]
        u_0 = U[2:]

        n_2 = _normalize(torch.linalg.cross(u_2, u_1), dim=-1)
        n_1 = _normalize(torch.linalg.cross(u_1, u_0), dim=-1)

        cosD = torch.sum(n_2 * n_1, -1)
        cosD = torch.clamp(cosD, -1 + eps, 1 - eps)
        D = torch.sign(torch.sum(u_2 * n_1, -1)) * torch.acos(cosD)

        D = F.pad(D, [1, 2])
        D = torch.reshape(D, [-1, 3])
        D_features = torch.cat([torch.cos(D), torch.sin(D)], 1)
        return D_features

    def _positional_embeddings(self, edge_index, num_embeddings=None, period_range=[2, 1000]):
        num_embeddings = num_embeddings or self.num_positional_embeddings
        d = edge_index[0] - edge_index[1]

        frequency = torch.exp(
            torch.arange(0, num_embeddings, 2, dtype=torch.float32, device=self.device)
            * -(np.log(10000.0) / num_embeddings)
        )
        angles = d.unsqueeze(-1) * frequency
        E = torch.cat((torch.cos(angles), torch.sin(angles)), -1)
        return E

    def _orientations(self, X):
        forward = _normalize(X[1:] - X[:-1])
        backward = _normalize(X[:-1] - X[1:])
        forward = F.pad(forward, [0, 0, 0, 1])
        backward = F.pad(backward, [0, 0, 1, 0])
        return torch.cat([forward.unsqueeze(-2), backward.unsqueeze(-2)], -2)

    def _sidechains(self, X):
        n, origin, c = X[:, 0], X[:, 1], X[:, 2]
        c, n = _normalize(c - origin), _normalize(n - origin)
        bisector = _normalize(c + n)
        perp = _normalize(torch.linalg.cross(c, n))
        vec = -bisector * math.sqrt(1 / 3) - perp * math.sqrt(2 / 3)
        return vec

    # ------------------------------------------------------------------

    def featurize(self, protein: dict) -> torch_geometric.data.Data:
        name = protein["name"]
        with torch.no_grad():
            coords = torch.as_tensor(
                protein["coords"], device=self.device, dtype=torch.float32
            )
            seq = torch.as_tensor(
                [LETTER_TO_NUM.get(a, 20) for a in protein["seq"]],
                device=self.device,
                dtype=torch.long,
            )

            assert len(seq) == coords.shape[0], (
                f"Sequence length {len(seq)} doesn't match coords {coords.shape[0]} for {name}. "
                f"This should be handled by extract_backbone_coords()."
            )
            mask = torch.isfinite(coords.sum(dim=(1, 2)))
            coords[~mask] = np.inf

            X_ca = coords[:, 1]

            if self.edge_method == "knn":
                edge_index = torch_cluster.knn_graph(X_ca, k=self.edge_value)
            elif self.edge_method == "eps":
                edge_index = torch_cluster.radius_graph(X_ca, r=self.edge_value)
            else:
                raise ValueError(f"Unknown edge method: {self.edge_method}")

            pos_embeddings = self._positional_embeddings(edge_index)
            E_vectors = X_ca[edge_index[0]] - X_ca[edge_index[1]]
            rbf = _rbf(E_vectors.norm(dim=-1), D_count=self.num_rbf, device=self.device)

            dihedrals = self._dihedrals(coords)
            orientations = self._orientations(X_ca)
            sidechains = self._sidechains(coords)

            node_s = dihedrals
            node_v = torch.cat([orientations, sidechains.unsqueeze(-2)], dim=-2)
            edge_s = torch.cat([rbf, pos_embeddings], dim=-1)
            edge_v = _normalize(E_vectors).unsqueeze(-2)

            node_s, node_v, edge_s, edge_v = map(
                torch.nan_to_num, (node_s, node_v, edge_s, edge_v)
            )

            label = protein.get("label", 0)
            y = _label_to_tensor(label, device=self.device)

        data = ProteinData(
            x=X_ca,
            seq=seq,
            name=name,
            resnum=protein["resnum"],
            node_s=node_s,
            node_v=node_v,
            edge_s=edge_s,
            edge_v=edge_v,
            edge_index=edge_index,
            mask=mask,
            y=y,
        )

        if "partition" in protein and protein["partition"] is not None:
            data.partition = protein["partition"]

        _attach_optional_fields(data, protein, device=self.device)

        return data


# ---------------------------------------------------------------------------
# GearNet featurizer
# ---------------------------------------------------------------------------

class GearNetFeaturizer(BaseFeaturizer):
    """Featurizer for GearNet / GearNet-Edge."""

    def __init__(self, edge_method, edge_value, device, num_angle_bin: Optional[int] = None):
        self.edge_method = edge_method
        self.edge_value = edge_value
        self.device = device
        self.num_angle_bin = num_angle_bin  # None for plain GearNet; set for GearNet-Edge

    @classmethod
    def from_config(cls, ds_cfg, enc_cfg=None) -> "GearNetFeaturizer":
        edge_types = ds_cfg.get("edge_types", "knn_30") if hasattr(ds_cfg, "get") else getattr(ds_cfg, "edge_types", "knn_30")
        edge_method, edge_value = _parse_edge_types(edge_types)
        device = ds_cfg.get("device", "cpu") if hasattr(ds_cfg, "get") else getattr(ds_cfg, "device", "cpu")
        num_angle_bin = None
        if enc_cfg is not None:
            num_angle_bin = (
                enc_cfg.get("num_angle_bin", None)
                if hasattr(enc_cfg, "get")
                else getattr(enc_cfg, "num_angle_bin", None)
            )
        return cls(edge_method, edge_value, device, num_angle_bin)

    def featurize(self, protein: dict) -> torch_geometric.data.Data:
        name = protein["name"]
        with torch.no_grad():
            coords = torch.as_tensor(
                protein["coords"], device=self.device, dtype=torch.float32
            )
            seq = torch.as_tensor(
                [LETTER_TO_NUM.get(a, 20) for a in protein["seq"]],
                device=self.device,
                dtype=torch.long,
            )

            assert len(seq) == coords.shape[0], (
                f"Sequence length {len(seq)} doesn't match coords {coords.shape[0]} for {name}. "
                f"This should be handled by extract_backbone_coords()."
            )

            mask = torch.isfinite(coords.sum(dim=(1, 2)))
            coords[~mask] = np.inf
            X_ca = coords[:, 1]
            num_nodes = seq.size(0)

            # Sequential edges for offsets: -2, -1, +1, +2
            seq_edge_src = []
            seq_edge_dst = []
            seq_edge_type = []
            node_idx = torch.arange(num_nodes, device=self.device, dtype=torch.long)
            for rel_id, offset in enumerate([-2, -1, 1, 2]):
                dst = node_idx + offset
                valid = (dst >= 0) & (dst < num_nodes)
                if valid.any():
                    src_valid = node_idx[valid]
                    dst_valid = dst[valid]
                    seq_edge_src.append(src_valid)
                    seq_edge_dst.append(dst_valid)
                    seq_edge_type.append(
                        torch.full(
                            (src_valid.size(0),),
                            rel_id,
                            device=self.device,
                            dtype=torch.long,
                        )
                    )

            if seq_edge_src:
                seq_edge_index = torch.stack(
                    [torch.cat(seq_edge_src), torch.cat(seq_edge_dst)], dim=0
                )
                seq_edge_type = torch.cat(seq_edge_type, dim=0)
            else:
                seq_edge_index = torch.empty((2, 0), device=self.device, dtype=torch.long)
                seq_edge_type = torch.empty((0,), device=self.device, dtype=torch.long)

            # Spatial edges
            if num_nodes <= 1:
                spatial_edge_index = torch.empty((2, 0), device=self.device, dtype=torch.long)
            elif self.edge_method == "knn":
                k = min(self.edge_value, num_nodes - 1)
                if k <= 0:
                    spatial_edge_index = torch.empty((2, 0), device=self.device, dtype=torch.long)
                else:
                    spatial_edge_index = torch_cluster.knn_graph(X_ca, k=k)
            elif self.edge_method == "eps":
                spatial_edge_index = torch_cluster.radius_graph(X_ca, r=self.edge_value)
            else:
                raise ValueError(f"Unknown edge method: {self.edge_method}")

            spatial_edge_type = torch.full(
                (spatial_edge_index.size(1),), 4, device=self.device, dtype=torch.long
            )

            edge_index = torch.cat([seq_edge_index, spatial_edge_index], dim=1)
            edge_type = torch.cat([seq_edge_type, spatial_edge_type], dim=0)

            node_feat = F.one_hot(seq, num_classes=NUM_AMINO_ACIDS).float()

            src_idx = edge_index[0]
            dst_idx = edge_index[1]
            seq_dist = (src_idx - dst_idx).abs().clamp(max=10)
            spatial_dist = (X_ca[src_idx] - X_ca[dst_idx]).norm(dim=-1, keepdim=True)

            edge_feat = torch.cat(
                [
                    F.one_hot(seq[src_idx], num_classes=NUM_AMINO_ACIDS).float(),
                    F.one_hot(seq[dst_idx], num_classes=NUM_AMINO_ACIDS).float(),
                    F.one_hot(edge_type, num_classes=5).float(),
                    F.one_hot(seq_dist, num_classes=11).float(),
                    spatial_dist,
                ],
                dim=-1,
            )

            node_feat, edge_feat = map(torch.nan_to_num, (node_feat, edge_feat))

            label = protein.get("label", 0)
            y = _label_to_tensor(label, device=self.device)

        data = ProteinData(
            x=X_ca,
            seq=seq,
            name=name,
            resnum=protein["resnum"],
            node_feat=node_feat,
            edge_index=edge_index,
            edge_feat=edge_feat,
            edge_type=edge_type,
            mask=mask,
            y=y,
        )

        if self.num_angle_bin is not None:
            from ..modules.encoders.gearnet_encoder import _build_line_graph
            lei, ab = _build_line_graph(edge_index, X_ca, self.num_angle_bin)
            data.line_edge_index = (
                lei if lei is not None
                else torch.empty((2, 0), dtype=torch.long, device=self.device)
            )
            data.angle_bins = (
                ab if ab is not None
                else torch.empty((0,), dtype=torch.long, device=self.device)
            )

        if "partition" in protein and protein["partition"] is not None:
            data.partition = protein["partition"]

        _attach_optional_fields(data, protein, device=self.device)

        return data


# ---------------------------------------------------------------------------
# Hybrid GVP + ESM2 featurizer
# ---------------------------------------------------------------------------

class GVPESMFeaturizer(GVPFeaturizer):
    """GVP featurizer with ESM2 embeddings concatenated to scalar node features."""

    def featurize(self, protein: dict) -> torch_geometric.data.Data:
        data = super().featurize(protein)

        cache_path = protein.get("esm2_cache_path")
        if cache_path is None:
            raise KeyError(
                f"Protein {protein['name']!r} is missing 'esm2_cache_path'. "
                "Run static ESM2 cache preparation before featurization."
            )

        with torch.no_grad():
            esm_features = torch.load(cache_path, map_location="cpu", weights_only=False)
            esm_features = esm_features.to(device=self.device, dtype=torch.float32)
            esm_features = torch.nan_to_num(esm_features)

            # Concatenate ESM embeddings to scalar node features: [N, 6] + [N, 640] -> [N, 646]
            data.node_s = torch.cat([data.node_s, esm_features], dim=-1)

        return data


# ---------------------------------------------------------------------------
# Hybrid GearNet + ESM2 featurizer
# ---------------------------------------------------------------------------

class GearNetESMFeaturizer(GearNetFeaturizer):
    """GearNet featurizer with ESM2 embeddings concatenated to node features."""

    def featurize(self, protein: dict) -> torch_geometric.data.Data:
        data = super().featurize(protein)

        cache_path = protein.get("esm2_cache_path")
        if cache_path is None:
            raise KeyError(
                f"Protein {protein['name']!r} is missing 'esm2_cache_path'. "
                "Run static ESM2 cache preparation before featurization."
            )

        with torch.no_grad():
            esm_features = torch.load(cache_path, map_location="cpu", weights_only=False)
            esm_features = esm_features.to(device=self.device, dtype=torch.float32)
            esm_features = torch.nan_to_num(esm_features)

            # Concatenate ESM embeddings to one-hot node features: [N, 21] + [N, 640] -> [N, 661]
            data.node_feat = torch.cat([data.node_feat, esm_features], dim=-1)

        return data


# ---------------------------------------------------------------------------
# Static ESM2 graph featurizer
# ---------------------------------------------------------------------------

class ESM2StaticGraphFeaturizer(BaseFeaturizer):
    """Featurizer for cached ESM2 node features on the structural graph."""

    def __init__(self, edge_method, edge_value, device):
        self.edge_method = edge_method
        self.edge_value = edge_value
        self.device = device

    @classmethod
    def from_config(cls, ds_cfg, enc_cfg=None) -> "ESM2StaticGraphFeaturizer":
        edge_types = (
            ds_cfg.get("edge_types", "knn_30")
            if hasattr(ds_cfg, "get")
            else getattr(ds_cfg, "edge_types", "knn_30")
        )
        edge_method, edge_value = _parse_edge_types(edge_types)
        device = (
            ds_cfg.get("device", "cpu")
            if hasattr(ds_cfg, "get")
            else getattr(ds_cfg, "device", "cpu")
        )
        return cls(edge_method, edge_value, device)

    def _build_edge_index(
        self,
        x_ca: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        valid_idx = mask.nonzero(as_tuple=True)[0]
        if valid_idx.numel() <= 1:
            return torch.empty((2, 0), dtype=torch.long, device=self.device)

        valid_x_ca = x_ca[valid_idx]
        if self.edge_method == "knn":
            k = min(self.edge_value, valid_idx.numel() - 1)
            if k <= 0:
                return torch.empty((2, 0), dtype=torch.long, device=self.device)
            edge_index_local = torch_cluster.knn_graph(valid_x_ca, k=k)
        elif self.edge_method == "eps":
            edge_index_local = torch_cluster.radius_graph(valid_x_ca, r=self.edge_value)
        else:
            raise ValueError(f"Unknown edge method: {self.edge_method}")

        return valid_idx[edge_index_local]

    def featurize(self, protein: dict) -> torch_geometric.data.Data:
        name = protein["name"]
        cache_path = protein.get("esm2_cache_path")
        if cache_path is None:
            raise KeyError(
                f"Protein {name!r} is missing 'esm2_cache_path'. "
                "Run static ESM2 cache preparation before featurization."
            )

        with torch.no_grad():
            coords = torch.as_tensor(
                protein["coords"], device=self.device, dtype=torch.float32
            )
            seq = torch.as_tensor(
                [LETTER_TO_NUM.get(a, 20) for a in protein["seq"]],
                device=self.device,
                dtype=torch.long,
            )

            assert len(seq) == coords.shape[0], (
                f"Sequence length {len(seq)} doesn't match coords {coords.shape[0]} for {name}. "
                f"This should be handled by extract_backbone_coords()."
            )

            node_features = torch.load(cache_path, map_location="cpu", weights_only=False)
            if not torch.is_tensor(node_features):
                raise TypeError(
                    f"Static ESM2 cache for {name!r} must be a tensor, got {type(node_features)}"
                )
            if node_features.ndim != 2:
                raise ValueError(
                    f"Static ESM2 cache for {name!r} must be 2D, got shape {tuple(node_features.shape)}"
                )
            if node_features.size(0) != len(seq):
                raise ValueError(
                    f"Static ESM2 cache length mismatch for {name!r}: "
                    f"expected {len(seq)}, got {node_features.size(0)}"
                )
            node_features = node_features.to(device=self.device, dtype=torch.float32)

            mask = torch.isfinite(coords.sum(dim=(1, 2)))
            coords[~mask] = np.inf
            x_ca = coords[:, 1]
            edge_index = self._build_edge_index(x_ca, mask)

            label = protein.get("label", 0)
            y = _label_to_tensor(label, device=self.device)

        data = ProteinData(
            x=x_ca,
            seq=seq,
            name=name,
            resnum=protein["resnum"],
            edge_index=edge_index,
            mask=mask,
            node_features=node_features,
            num_nodes=len(seq),
            y=y,
        )

        if "partition" in protein and protein["partition"] is not None:
            data.partition = protein["partition"]

        _attach_optional_fields(data, protein, device=self.device)

        return data


# ---------------------------------------------------------------------------
# Registry and factory
# ---------------------------------------------------------------------------

FEATURIZER_REGISTRY = {
    "gvp": GVPFeaturizer,
    "gearnet": GearNetFeaturizer,
    "gearnet_edge": GearNetFeaturizer,  # same featurization as gearnet
    "esm2_static": ESM2StaticGraphFeaturizer,
    "gvp_esm": GVPESMFeaturizer,
    "gearnet_esm": GearNetESMFeaturizer,
    "gearnet_edge_esm": GearNetESMFeaturizer,
}


def build_featurizer(cfg) -> BaseFeaturizer:
    """Build the appropriate featurizer from a full config object.

    Args:
        cfg: Config with ``cfg.datasets`` and ``cfg.encoders.name``.

    Returns:
        A ``BaseFeaturizer`` instance ready to call ``.featurize(protein)``.
    """
    ds_cfg = cfg.datasets
    enc_cfg = cfg.get("encoders", {}) if hasattr(cfg, "get") else getattr(cfg, "encoders", {})
    encoder_name = resolve_encoder_name(enc_cfg)
    if encoder_name not in FEATURIZER_REGISTRY:
        raise ValueError(
            f"Unknown encoder '{encoder_name}'. Supported: {list(FEATURIZER_REGISTRY)}"
        )
    cls = FEATURIZER_REGISTRY[encoder_name]
    return cls.from_config(ds_cfg, enc_cfg)
