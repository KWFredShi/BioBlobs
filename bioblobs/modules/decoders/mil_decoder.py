"""
MIL Decoder Module

Implements Multiple Instance Learning (MIL) decoder for protein blob classification.
Wraps AttentionMILHead to handle variable-length cluster features from partitioner.

This decoder combines pooling + classification in a single module:
- Pads cluster features to max_clusters
- Creates attention mask for valid clusters
- Applies attention-based MIL pooling
- Returns logits + attention weights
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Dict, Optional


def rank_blob_importance(
    attention_weights: torch.Tensor,
    mask: torch.Tensor,
    top_k: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Rank valid blobs by MIL attention scores.

    Args:
        attention_weights: [B, K] attention scores from the MIL head
        mask: [B, K] boolean mask (True for valid blobs)
        top_k: Optional number of blobs to keep per protein. ``None`` keeps all.

    Returns:
        importance_values: [B, S] tensor of sorted attention scores
        importance_indices: [B, S] tensor of sorted local blob indices

    Notes:
        - Invalid / padded blobs are excluded from ranking.
        - Ties preserve lower original blob indices via stable sorting.
        - Output is padded with ``-inf`` / ``-1`` where proteins have fewer than
          ``S`` valid blobs.
    """
    if attention_weights.ndim != 2 or mask.ndim != 2:
        raise ValueError("attention_weights and mask must both be 2D tensors")
    if attention_weights.shape != mask.shape:
        raise ValueError("attention_weights and mask must have identical shapes")
    if top_k is not None and top_k <= 0:
        raise ValueError("top_k must be positive when provided")

    batch_size = attention_weights.shape[0]
    valid_counts = mask.sum(dim=-1)
    max_valid = int(valid_counts.max().item()) if batch_size > 0 else 0
    if max_valid == 0:
        return (
            attention_weights.new_full((batch_size, 0), float("-inf")),
            torch.empty((batch_size, 0), dtype=torch.long, device=mask.device),
        )

    selected_width = max_valid if top_k is None else min(top_k, max_valid)
    importance_values = attention_weights.new_full(
        (batch_size, selected_width), float("-inf")
    )
    importance_indices = torch.full(
        (batch_size, selected_width),
        -1,
        dtype=torch.long,
        device=mask.device,
    )

    for batch_idx in range(batch_size):
        valid_idx = mask[batch_idx].nonzero(as_tuple=True)[0]
        if valid_idx.numel() == 0:
            continue

        valid_scores = attention_weights[batch_idx, valid_idx]
        ranking = torch.argsort(valid_scores, descending=True, stable=True)
        ranked_idx = valid_idx[ranking]
        ranked_scores = attention_weights[batch_idx, ranked_idx]

        keep = ranked_idx.numel() if top_k is None else min(top_k, ranked_idx.numel())
        importance_values[batch_idx, :keep] = ranked_scores[:keep]
        importance_indices[batch_idx, :keep] = ranked_idx[:keep]

    return importance_values, importance_indices


class AttentionMILHead(nn.Module):
    """
    Attention-based Multiple Instance Learning head for blob classification.

    Architecture:
        1. Instance scoring: u_k = φ(b_k) where φ is a linear projection
        2. Attention computation: α_k = softmax(a(b_k)) over valid blobs
        3. Bag aggregation: z = Σ α_k * u_k
        4. Classification: ŷ = softmax(W * z)

    Args:
        embedding_dim: Dimension of blob embeddings (D)
        num_classes: Number of output classes
        dropout: Dropout rate for regularization

    Shapes:
        Input:
            blob_embeddings: [B, K, D] where B=batch, K=max_blobs, D=embedding_dim
            mask: [B, K] boolean tensor (True for valid blobs, False for padding)
        Output:
            logits: [B, num_classes]
            attention_weights: [B, K] normalized importance scores
    """

    def __init__(
        self, embedding_dim: int = 100, num_classes: int = 2, dropout: float = 0.1
    ):
        super().__init__()

        self.embedding_dim = embedding_dim
        self.num_classes = num_classes

        # Instance scoring network φ: [D] → [D]
        self.instance_scorer = nn.Linear(embedding_dim, embedding_dim)

        # Attention gate a: [D] → [1]
        self.attention_gate = nn.Linear(embedding_dim, 1)

        # Bag-level classifier W: [D] → [num_classes]
        self.classifier = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(embedding_dim, num_classes)
        )

        self.dropout = nn.Dropout(dropout)

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Initialize network weights."""
        nn.init.xavier_uniform_(self.instance_scorer.weight)
        nn.init.zeros_(self.instance_scorer.bias)

        nn.init.xavier_uniform_(self.attention_gate.weight)
        nn.init.zeros_(self.attention_gate.bias)

        nn.init.xavier_uniform_(self.classifier[1].weight)
        nn.init.zeros_(self.classifier[1].bias)

    def forward(
        self, blob_embeddings: torch.Tensor, mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through MIL head.

        Args:
            blob_embeddings: [B, K, D] blob feature vectors
            mask: [B, K] boolean mask (True = valid blob, False = padding)

        Returns:
            logits: [B, num_classes] class predictions
            attention_weights: [B, K] normalized importance scores (sum to 1)
        """
        B, K, D = blob_embeddings.shape

        # Step 1: Instance scoring φ(b_k) → [B, K, D]
        instance_features = self.instance_scorer(blob_embeddings)  # [B, K, D]
        instance_features = F.relu(instance_features)
        instance_features = self.dropout(instance_features)

        # Step 2: Compute attention logits a(b_k) → [B, K, 1]
        attention_logits = self.attention_gate(blob_embeddings)  # [B, K, 1]
        attention_logits = attention_logits.squeeze(-1)  # [B, K]

        # Step 3: Mask invalid blobs (padding)
        attention_logits = self._apply_mask(attention_logits, mask)

        # Step 4: Normalize to get attention weights α_k
        attention_weights = F.softmax(attention_logits, dim=-1)  # [B, K]

        # Ensure masked positions have exactly zero attention
        attention_weights = attention_weights * mask.float()

        # Renormalize to ensure sum = 1.0 over valid blobs
        attention_sum = attention_weights.sum(dim=-1, keepdim=True).clamp(min=1e-9)
        attention_weights = attention_weights / attention_sum

        # Step 5: Weighted aggregation z = Σ α_k * u_k
        bag_representation = torch.einsum(
            "bk,bkd->bd", attention_weights, instance_features
        )

        # Step 6: Classification
        logits = self.classifier(bag_representation)  # [B, num_classes]

        return logits, attention_weights

    def _apply_mask(self, scores: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Apply mask to attention scores by setting invalid positions to -inf."""
        return scores.masked_fill(~mask, float("-inf"))

    def get_blob_importance_ranking(
        self,
        attention_weights: torch.Tensor,
        mask: torch.Tensor,
        top_k: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Convenience wrapper for ranking MIL blobs by attention."""
        return rank_blob_importance(attention_weights, mask, top_k=top_k)

    def get_instance_predictions(
        self, blob_embeddings: torch.Tensor, mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get per-blob class scores from the MIL instance scorer.

        Args:
            blob_embeddings: [B, K, D] blob embeddings
            mask: [B, K] boolean mask

        Returns:
            instance_logits: [B, K, C] per-blob class logits
            instance_probabilities: [B, K, C] per-blob class probabilities
        """
        B, K, D = blob_embeddings.shape
        instance_features = self.instance_scorer(blob_embeddings)
        instance_features = F.relu(instance_features)

        flat_features = instance_features.reshape(B * K, D)
        flat_logits = self.classifier(flat_features)
        instance_logits = flat_logits.reshape(B, K, self.num_classes)
        instance_probabilities = F.softmax(instance_logits, dim=-1)

        valid_mask = mask.unsqueeze(-1).float()
        instance_logits = instance_logits * valid_mask
        instance_probabilities = instance_probabilities * valid_mask

        return instance_logits, instance_probabilities


class MILDecoder(nn.Module):
    """
    MIL-based decoder that handles variable-length cluster features.
    
    Combines pooling + classification for Multiple Instance Learning:
    - Accepts cluster features from partitioner (variable K per protein)
    - Pads to max_clusters and creates mask
    - Applies attention-based MIL pooling
    - Returns logits + attention weights for interpretability
    
    Args:
        input_dim: Dimension of cluster embeddings (from encoder)
        num_classes: Number of output classes
        dropout: Dropout rate (default: 0.1)
        return_attention: Return attention weights in extra dict (default: True)
        max_clusters: Manual override for max clusters (default: None = auto-detect)
    
    Example:
        >>> decoder = MILDecoder(input_dim=100, num_classes=3)
        >>> # After partitioner: cluster_features [total_clusters, 100]
        >>> logits, extra = decoder(batch_data)
        >>> attention = extra['attention_weights']  # [B, max_K]
    """

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        dropout: float = 0.1,
        return_attention: bool = True,
        max_clusters: Optional[int] = None,
    ):
        super().__init__()
        
        self.input_dim = input_dim
        self.embedding_dim = input_dim  # Alias for compatibility
        self.num_classes = num_classes
        self.return_attention = return_attention
        self.max_clusters = max_clusters
        
        # Core MIL head
        self.mil_head = AttentionMILHead(
            embedding_dim=input_dim,
            num_classes=num_classes,
            dropout=dropout,
        )

    def forward(self, batch_data) -> Tuple[torch.Tensor, Dict]:
        """
        Forward pass through MIL decoder.
        
        Args:
            batch_data: PyTorch Geometric Batch object with:
                - cluster_features: [total_clusters, D] from partitioner
                - cluster_batch: [total_clusters] cluster → protein mapping
        
        Returns:
            logits: [B, num_classes] classification logits
            extra: Dict with optional attention weights and mask
        """
        # Extract cluster features and batch assignment
        cluster_features = batch_data.cluster_features
        cluster_batch = batch_data.cluster_batch
        
        # Prepare padded batch with mask
        padded_features, mask = self._prepare_mil_batch(
            cluster_features, cluster_batch, self.max_clusters
        )
        
        # Forward through MIL head
        logits, attention_weights = self.mil_head(padded_features, mask)
        instance_logits, instance_probabilities = (
            self.mil_head.get_instance_predictions(padded_features, mask)
        )
        
        # Package auxiliary outputs
        extra = {}
        if self.return_attention:
            extra['attention_weights'] = attention_weights
            extra['cluster_mask'] = mask
            extra['instance_logits'] = instance_logits
            extra['instance_probabilities'] = instance_probabilities
            cluster_presence = getattr(batch_data, "cluster_presence", None)
            if cluster_presence is not None:
                padded_presence, _ = self._prepare_mil_batch(
                    cluster_presence.unsqueeze(-1),
                    cluster_batch,
                    self.max_clusters,
                )
                padded_presence = padded_presence.squeeze(-1)
                extra['cluster_presence'] = padded_presence
                threshold = getattr(batch_data, "cluster_presence_threshold", 0.5)
                extra['num_active_clusters_per_protein'] = (
                    (padded_presence > float(threshold)).sum(dim=-1)
                )
            # Also store cluster counts per protein for analysis
            batch_size = cluster_batch.max().item() + 1
            num_clusters = torch.tensor(
                [(cluster_batch == i).sum().item() for i in range(batch_size)],
                device=cluster_features.device
            )
            extra['num_clusters_per_protein'] = num_clusters
        
        return logits, extra

    def _prepare_mil_batch(
        self,
        cluster_features: torch.Tensor,
        cluster_batch: torch.Tensor,
        max_clusters: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Convert partitioner output to MIL input format.
        
        Transforms:
            cluster_features: [total_clusters, D] → [B, max_K, D]
            cluster_batch: [total_clusters] → mask: [B, max_K]
        
        Args:
            cluster_features: Concatenated cluster features from all proteins
            cluster_batch: Maps each cluster to its protein index
            max_clusters: Maximum number of clusters (None = auto-detect from batch)
        
        Returns:
            padded_features: [B, max_K, D] zero-padded cluster features
            mask: [B, max_K] boolean mask (True = valid, False = padding)
        """
        device = cluster_features.device
        batch_size = cluster_batch.max().item() + 1
        
        # Count clusters per protein
        num_clusters = [
            (cluster_batch == i).sum().item() for i in range(batch_size)
        ]
        
        # Determine max clusters
        if max_clusters is None:
            max_clusters = max(num_clusters)
        
        D = cluster_features.shape[-1]
        
        # Initialize padded tensor and mask
        padded = torch.zeros(batch_size, max_clusters, D, device=device)
        mask = torch.zeros(batch_size, max_clusters, dtype=torch.bool, device=device)
        
        # Fill in cluster features for each protein
        for i in range(batch_size):
            cluster_idx = (cluster_batch == i).nonzero(as_tuple=True)[0]
            n = len(cluster_idx)
            
            # Clip if exceeds max_clusters (shouldn't happen if max_clusters=None)
            n = min(n, max_clusters)
            
            padded[i, :n] = cluster_features[cluster_idx[:n]]
            mask[i, :n] = True
        
        return padded, mask

    def get_output_dim(self) -> int:
        """Return output dimension (for compatibility)."""
        return self.num_classes


def create_mil_decoder(
    input_dim: int,
    num_classes: int,
    dropout: float = 0.1,
    return_attention: bool = True,
) -> MILDecoder:
    """
    Factory function to create MIL decoder with standard settings.
    
    Args:
        input_dim: Cluster embedding dimension
        num_classes: Number of output classes
        dropout: Dropout rate
        return_attention: Return attention weights for analysis
    
    Returns:
        Initialized MILDecoder instance
    """
    return MILDecoder(
        input_dim=input_dim,
        num_classes=num_classes,
        dropout=dropout,
        return_attention=return_attention,
    )
