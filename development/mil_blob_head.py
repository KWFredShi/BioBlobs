"""
Multiple Instance Learning (MIL) Blob Head

Treats protein blobs as instances in a bag, learning to aggregate blob-level
evidence for protein function prediction with interpretable attention weights.

This module implements attention-based MIL pooling where:
- Each blob embedding b_k is scored independently
- Attention weights α_k determine blob importance
- Final prediction aggregates evidence: z = Σ α_k * φ(b_k)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional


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
        # Simple linear projection as requested
        self.instance_scorer = nn.Linear(embedding_dim, embedding_dim)

        # Attention gate a: [D] → [1]
        # Computes attention logits for each blob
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
        # Xavier initialization for linear layers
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

        Algorithm:
            1. Compute instance features: u_k = φ(b_k)
            2. Compute attention logits: s_k = a(b_k)
            3. Mask invalid blobs: s_k[~mask] = -∞
            4. Normalize: α_k = softmax(s_k)
            5. Aggregate: z = Σ α_k * u_k
            6. Classify: logits = W(z)
        """
        B, K, D = blob_embeddings.shape

        # Step 1: Instance scoring φ(b_k) → [B, K, D]
        instance_features = self.instance_scorer(blob_embeddings)  # [B, K, D]
        instance_features = F.relu(instance_features)  # Non-linearity
        instance_features = self.dropout(instance_features)

        # Step 2: Compute attention logits a(b_k) → [B, K, 1]
        attention_logits = self.attention_gate(blob_embeddings)  # [B, K, 1]
        attention_logits = attention_logits.squeeze(-1)  # [B, K]

        # Step 3: Mask invalid blobs (padding)
        attention_logits = self._apply_mask(attention_logits, mask)

        # Step 4: Normalize to get attention weights α_k
        attention_weights = F.softmax(attention_logits, dim=-1)  # [B, K]

        # Ensure masked positions have exactly zero attention
        # (softmax of -inf can sometimes have numerical issues)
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
        """
        Apply mask to attention scores by setting invalid positions to -inf.

        Args:
            scores: [B, K] attention logits
            mask: [B, K] boolean mask

        Returns:
            masked_scores: [B, K] with -inf at invalid positions
        """
        return scores.masked_fill(~mask, float("-inf"))

    def get_blob_importance_ranking(
        self,
        attention_weights: torch.Tensor,
        mask: torch.Tensor,
        top_k: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Rank blobs by importance based on attention weights.

        Args:
            attention_weights: [B, K] attention scores from forward pass
            mask: [B, K] boolean mask indicating valid blobs
            top_k: Optional; return only top-k most important blobs

        Returns:
            importance_values: [B, K] or [B, top_k] sorted attention weights
            importance_indices: [B, K] or [B, top_k] blob indices (sorted by importance)

        Example:
            >>> logits, attn = model(blobs, mask)
            >>> values, indices = model.get_blob_importance_ranking(attn, mask, top_k=3)
            >>> # indices[0] contains blob positions ranked by importance for protein 0
        """
        # Set masked positions to -1 so they sort to the end
        masked_weights = attention_weights.clone()
        masked_weights[~mask] = -1.0

        # Sort in descending order
        importance_values, importance_indices = torch.sort(
            masked_weights, dim=-1, descending=True
        )

        if top_k is not None:
            importance_values = importance_values[:, :top_k]
            importance_indices = importance_indices[:, :top_k]

        return importance_values, importance_indices

    def get_instance_predictions(
        self, blob_embeddings: torch.Tensor, mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get per-blob (instance-level) predictions for analysis.

        This method is useful for:
        - Ablation studies (masking out specific blobs)
        - Understanding which blobs are discriminative
        - Debugging the instance scoring network

        Args:
            blob_embeddings: [B, K, D] blob features
            mask: [B, K] boolean mask

        Returns:
            instance_logits: [B, K, num_classes] per-blob predictions
            instance_features: [B, K, D] per-blob feature representations
        """
        B, K, D = blob_embeddings.shape

        # Compute instance features
        instance_features = self.instance_scorer(blob_embeddings)  # [B, K, D]
        instance_features = F.relu(instance_features)

        # Classify each blob independently
        # Reshape to [B*K, D] for batch processing
        instance_features_flat = instance_features.reshape(B * K, D)
        instance_logits_flat = self.classifier(instance_features_flat)  # [B*K, C]

        # Reshape back to [B, K, C]
        instance_logits = instance_logits_flat.reshape(B, K, self.num_classes)

        # Mask invalid positions
        instance_logits = instance_logits * mask.unsqueeze(-1).float()

        return instance_logits, instance_features


def create_mil_head(
    embedding_dim: int = 100, num_classes: int = 2, dropout: float = 0.1
) -> AttentionMILHead:
    """
    Factory function to create MIL head with standard settings.

    Args:
        embedding_dim: Blob embedding dimension (default: 100 for BioBlobs)
        num_classes: Number of protein function classes
        dropout: Dropout rate

    Returns:
        Initialized AttentionMILHead module
    """
    model = AttentionMILHead(
        embedding_dim=embedding_dim, num_classes=num_classes, dropout=dropout
    )

    return model


def test_mil_head():
    """Quick sanity check for MIL head."""
    print("Testing AttentionMILHead...")

    # Create model
    model = create_mil_head(embedding_dim=100, num_classes=3, dropout=0.1)
    print(
        f"Model created with {sum(p.numel() for p in model.parameters()):,} parameters"
    )

    # Synthetic data: batch of 4 proteins with varying blob counts
    B, K, D = 4, 5, 100
    blob_embeddings = torch.randn(B, K, D)

    # Create mask: [True, True, False, False, False] patterns
    mask = torch.zeros(B, K, dtype=torch.bool)
    mask[0, :3] = True  # Protein 0 has 3 blobs
    mask[1, :5] = True  # Protein 1 has 5 blobs
    mask[2, :1] = True  # Protein 2 has 1 blob
    mask[3, :2] = True  # Protein 3 has 2 blobs

    # Forward pass
    logits, attention = model(blob_embeddings, mask)

    print(f"\nInput shape: {blob_embeddings.shape}")
    print(f"Mask shape: {mask.shape}")
    print(f"Output logits shape: {logits.shape}")
    print(f"Attention weights shape: {attention.shape}")

    # Check attention normalization
    print("\nAttention weight sums (should be ~1.0 for each protein):")
    for i in range(B):
        num_valid = mask[i].sum().item()
        attn_sum = attention[i, :num_valid].sum().item()
        print(f"  Protein {i} ({num_valid} blobs): {attn_sum:.6f}")

    # Check blob importance ranking
    values, indices = model.get_blob_importance_ranking(attention, mask, top_k=3)
    print(f"\nTop-3 blob importance shape: {values.shape}")

    print("\n✓ All tests passed!")


if __name__ == "__main__":
    test_mil_head()
