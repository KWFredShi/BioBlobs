"""
Modular BioBlobs Framework

A flexible framework orchestrating protein encoders, partitioners, codebooks, and decoders
for protein structure classification tasks.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig
from hydra.utils import instantiate
from typing import Optional, Tuple
from torch_scatter import scatter_mean, scatter_sum, scatter_max


class BioBlobsFramework(nn.Module):
    """
    Modular framework orchestrating encoder, partitioner, codebook, and decoder.
    
    Components can be swapped via configuration:
    - Encoder: GVP, ESM, GearNet (via Hydra instantiate)
    - Partitioner: Optional (can be disabled)
    - Codebook: Optional (can be disabled)
    - Decoder: MLP or other architectures
    
    Simple path (no partitioner/codebook):
        encoder → pooling → decoder
    
    Full path (with partitioner and codebook):
        encoder → partitioner → codebook → decoder
    """
    
    def __init__(self, cfg: DictConfig, num_classes: int):
        """
        Initialize framework from Hydra config.
        
        Args:
            cfg: Config with keys 'encoders', 'partitioners', 'codebooks', 'decoders'
            num_classes: Number of output classes
        """
        super().__init__()
        
        # Build components using Hydra instantiate
        self.encoder = instantiate(cfg.encoders)
        self.partitioner = self._build_partitioner(cfg.partitioners)
        self.codebook = self._build_codebook(cfg.codebooks)
        self.decoder = self._build_decoder(cfg.decoders, num_classes)
        
        # Pooling strategy when partitioner is disabled
        self.pooling = cfg.get('pooling', 'mean')
        self.num_classes = num_classes
    
    def _build_partitioner(self, cfg):
        """
        Build partitioner if enabled, else return None.
        
        Args:
            cfg: Partitioner config with 'enabled' flag
            
        Returns:
            Partitioner instance or None
        """
        if cfg.get('enabled', False):
            return instantiate(cfg)
        return None
    
    def _build_codebook(self, cfg):
        """
        Build codebook if enabled, else return None.
        
        Args:
            cfg: Codebook config with 'enabled' flag
            
        Returns:
            Codebook instance or None
        """
        if cfg.get('enabled', False):
            return instantiate(cfg)
        return None
    
    def _build_decoder(self, cfg, num_classes):
        """
        Build decoder with auto-wired dimensions.
        
        Args:
            cfg: Decoder config
            num_classes: Number of output classes
            
        Returns:
            Decoder instance
        """
        input_dim = self.encoder.get_output_dim()
        return instantiate(cfg, input_dim=input_dim, num_classes=num_classes)
    
    def forward(self, h_V, edge_index, h_E, seq=None, batch=None, return_importance=False):
        """
        Forward pass through the framework.
        
        Simple path (no partitioner/codebook):
            encoder → pooling → decoder
        
        Full path (with partitioner and codebook):
            encoder → partitioner → codebook → decoder
        
        Args:
            h_V: Node features (scalar, vector) tuple
            edge_index: Edge connectivity [2, num_edges]
            h_E: Edge features (scalar, vector) tuple
            seq: Optional sequence tensor
            batch: Batch assignment vector
            return_importance: Whether to return importance scores
            
        Returns:
            logits: Classification logits [batch_size, num_classes]
            extra: Dict with additional outputs (assignment_matrix, etc.)
        """
        # Encode protein graph to node features
        node_features = self.encoder(h_V, edge_index, h_E, seq)
        
        # Handle batch indices
        if batch is None:
            batch = torch.zeros(
                node_features.size(0), dtype=torch.long, device=node_features.device
            )
        
        # Branch based on whether partitioner is enabled
        if self.partitioner is not None:
            # Full path: partitioner → codebook → decoder
            logits, extra = self._forward_with_partitioner(
                node_features, edge_index, batch, return_importance
            )
        else:
            # Simple path: pooling → decoder
            logits, extra = self._forward_simple(node_features, batch)
        
        return logits, extra
    
    def _forward_simple(self, node_features, batch):
        """
        Simple forward path without partitioner or codebook.
        
        Args:
            node_features: Node features [num_nodes, feature_dim]
            batch: Batch assignment vector
            
        Returns:
            logits: Classification logits
            extra: Empty dict
        """
        # Pool node features to graph level
        graph_features = self._pool_nodes(node_features, batch)
        
        # Decode to class logits
        logits = self.decoder(graph_features)
        
        extra = {}
        return logits, extra
    
    def _forward_with_partitioner(self, node_features, edge_index, batch, return_importance=False):
        """
        Full forward path with partitioner and optional codebook.
        
        Args:
            node_features: Node features [num_nodes, feature_dim]
            edge_index: Edge connectivity
            batch: Batch assignment vector
            return_importance: Whether to return importance scores
            
        Returns:
            logits: Classification logits
            extra: Dict with partitioner outputs
        """
        # TODO: Implement partitioner path
        # This is a stub - actual implementation needed when partitioner is used
        pass
    
    def _pool_nodes(self, node_features, batch):
        """
        Pool node features to graph level.
        
        Args:
            node_features: Node features [num_nodes, feature_dim]
            batch: Batch assignment vector [num_nodes]
            
        Returns:
            graph_features: Pooled features [batch_size, feature_dim]
        """
        if self.pooling == "mean":
            return scatter_mean(node_features, batch, dim=0)
        elif self.pooling == "max":
            return scatter_max(node_features, batch, dim=0)[0]
        elif self.pooling == "sum":
            return scatter_sum(node_features, batch, dim=0)
        else:
            return scatter_mean(node_features, batch, dim=0)
    
    def compute_loss(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Compute classification loss.
        
        Args:
            logits: Classification logits [batch_size, num_classes]
            labels: Ground truth labels [batch_size]
            
        Returns:
            loss: Cross-entropy loss
        """
        return F.cross_entropy(logits, labels)
    
    def compute_total_loss(
        self, logits: torch.Tensor, labels: torch.Tensor, extra: dict
    ) -> Tuple[torch.Tensor, dict]:
        """
        Compute total loss with VQ, coverage, and cardinality components.
        
        Args:
            logits: Classification logits [batch_size, num_classes]
            labels: Ground truth labels [batch_size]
            extra: Extra outputs from forward pass
            
        Returns:
            total_loss: Aggregated loss
            metrics: Dict of scalar metrics for logging
        """
        # Base classification loss
        loss_cls = self.compute_loss(logits, labels)
        
        # TODO: Add VQ, coverage, and cardinality losses when components are enabled
        # For now, just return classification loss
        total_loss = loss_cls
        
        metrics = {
            "loss/total": float(total_loss.detach().cpu()),
            "loss/cls": float(loss_cls.detach().cpu()),
        }
        
        return total_loss, metrics
    
    def predict(
        self,
        h_V: Tuple[torch.Tensor, torch.Tensor],
        edge_index: torch.Tensor,
        h_E: Tuple[torch.Tensor, torch.Tensor],
        seq: Optional[torch.Tensor] = None,
        batch: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Get class predictions.
        
        Args:
            h_V: Node features (scalar, vector)
            edge_index: Edge connectivity
            h_E: Edge features (scalar, vector)
            seq: Optional sequence tensor
            batch: Batch vector
            
        Returns:
            predictions: Predicted class indices [batch_size]
        """
        with torch.no_grad():
            logits, _ = self.forward(h_V, edge_index, h_E, seq, batch)
            return torch.argmax(logits, dim=-1)
    
    def predict_proba(
        self,
        h_V: Tuple[torch.Tensor, torch.Tensor],
        edge_index: torch.Tensor,
        h_E: Tuple[torch.Tensor, torch.Tensor],
        seq: Optional[torch.Tensor] = None,
        batch: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Get class probabilities.
        
        Args:
            h_V: Node features (scalar, vector)
            edge_index: Edge connectivity
            h_E: Edge features (scalar, vector)
            seq: Optional sequence tensor
            batch: Batch vector
            
        Returns:
            probabilities: Class probabilities [batch_size, num_classes]
        """
        with torch.no_grad():
            logits, _ = self.forward(h_V, edge_index, h_E, seq, batch)
            return torch.softmax(logits, dim=-1)
    
    def update_epoch(self) -> None:
        """
        Update epoch counter for temperature annealing.
        
        Called at the end of each epoch to update component states
        (e.g., partitioner temperature annealing).
        """
        if self.partitioner is not None and hasattr(self.partitioner, 'update_epoch'):
            self.partitioner.update_epoch()
    
    def freeze_backbone_for_codebook(self) -> None:
        """
        Freeze encoder and decoder, train only codebook.
        
        Useful for codebook initialization or fine-tuning.
        """
        # Freeze encoder
        for param in self.encoder.parameters():
            param.requires_grad = False
        
        # Freeze decoder
        for param in self.decoder.parameters():
            param.requires_grad = False
        
        # Freeze partitioner if exists
        if self.partitioner is not None:
            for param in self.partitioner.parameters():
                param.requires_grad = False
        
        # Unfreeze codebook if exists
        if self.codebook is not None:
            for param in self.codebook.parameters():
                param.requires_grad = True
    
    def unfreeze_all(self) -> None:
        """
        Unfreeze all parameters for joint training.
        """
        for param in self.parameters():
            param.requires_grad = True
    
    def extract_cluster_embeddings(
        self,
        h_V: Tuple[torch.Tensor, torch.Tensor],
        edge_index: torch.Tensor,
        h_E: Tuple[torch.Tensor, torch.Tensor],
        seq: Optional[torch.Tensor] = None,
        batch: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Extract cluster embeddings without quantization.
        
        Only works when partitioner is enabled.
        
        Args:
            h_V: Node features (scalar, vector)
            edge_index: Edge connectivity
            h_E: Edge features (scalar, vector)
            seq: Optional sequence tensor
            batch: Batch vector
            
        Returns:
            cluster_features: Cluster embeddings [batch_size, max_clusters, feature_dim]
            cluster_valid_mask: Boolean mask for valid clusters [batch_size, max_clusters]
        """
        if self.partitioner is None:
            raise ValueError("Partitioner is not enabled. Cannot extract cluster embeddings.")
        
        # TODO: Implement cluster extraction when partitioner is used
        pass
    
    def kmeans_init_from_loader(
        self, loader, max_batches: int = 50, device: Optional[torch.device] = None
    ) -> None:
        """
        Initialize codebook with k-means on cluster embeddings.
        
        Only works when both partitioner and codebook are enabled.
        
        Args:
            loader: DataLoader yielding batches
            max_batches: Maximum number of batches to sample
            device: Optional device override
        """
        if self.codebook is None:
            raise ValueError("Codebook is not enabled. Cannot initialize.")
        
        if self.partitioner is None:
            raise ValueError("Partitioner is not enabled. Cannot extract clusters for init.")
        
        # TODO: Implement k-means initialization when codebook is used
        pass
    
    def get_cluster_analysis(
        self,
        h_V: Tuple[torch.Tensor, torch.Tensor],
        edge_index: torch.Tensor,
        h_E: Tuple[torch.Tensor, torch.Tensor],
        seq: Optional[torch.Tensor] = None,
        batch: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        """
        Get cluster importance scores and statistics.
        
        Only works when partitioner is enabled.
        
        Args:
            h_V: Node features (scalar, vector)
            edge_index: Edge connectivity
            h_E: Edge features (scalar, vector)
            seq: Optional sequence tensor
            batch: Batch vector
            
        Returns:
            predictions: Class predictions [batch_size]
            probabilities: Class probabilities [batch_size, num_classes]
            importance_scores: Cluster importance weights [batch_size, max_clusters]
            stats: Dict with clustering statistics
        """
        if self.partitioner is None:
            raise ValueError("Partitioner is not enabled. Cannot analyze clusters.")
        
        # TODO: Implement cluster analysis when partitioner is used
        pass


# Backward compatibility alias
BioBlobsModel = BioBlobsFramework
