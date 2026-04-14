"""
Instance-Level MIL Decoder

Implements the instance-level MIL paradigm (Ilse et al., 2018):
each blob is classified independently, then the protein prediction
is derived by taking the max class number across blobs.

Pipeline:
    blob_features [B, K, D]
    → per-blob classifier → blob_logits [B, K, C]
    → Gumbel-Softmax → blob_onehot [B, K, C]  (≈ one-hot commitment)
    → dot with class indices → blob_class [B, K]  (scalar per blob)
    → LogSumExp over K → protein_class [B]  (smooth max)
    → loss against true class index

The max-of-class-numbers constraint forces all blobs to coordinate:
no blob may predict a class index higher than the true class, which
regularizes blob formation and improves cross-seed consistency.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Dict, Optional


class InstanceMILDecoder(nn.Module):
    """
    Instance-level MIL decoder: classify each blob, take max class number.

    Args:
        input_dim: Blob embedding dimension (from encoder).
        num_classes: Number of output classes.
        dropout: Dropout rate in per-blob classifier.
        tau_gumbel: Gumbel-Softmax temperature (lower = harder commitment).
        tau_lse: LogSumExp temperature for max over blobs (higher = harder max).
        lambda_entropy: Weight of per-blob entropy penalty in the loss.
        num_blobs_per_protein: Fixed blob count (None = auto-detect from batch).
    """

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        dropout: float = 0.1,
        tau_gumbel: float = 1.0,
        tau_lse: float = 1.0,
        lambda_entropy: float = 0.1,
        num_blobs_per_protein: Optional[int] = None,
    ):
        super().__init__()

        self.input_dim = input_dim
        self.num_classes = num_classes
        self.tau_gumbel = tau_gumbel
        self.tau_lse = tau_lse
        self.lambda_entropy = lambda_entropy
        self.num_blobs_per_protein = num_blobs_per_protein

        # Per-blob classifier: blob features → class logits
        self.classifier = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, input_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(input_dim, num_classes),
        )

        # Fixed class index vector [0, 1, 2, ..., C-1]
        self.register_buffer(
            "class_indices",
            torch.arange(num_classes, dtype=torch.float32),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.classifier:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, batch_data) -> Tuple[torch.Tensor, Dict]:
        """
        Forward pass.

        Args:
            batch_data: Batch object with blob_features and blob_batch.

        Returns:
            protein_class: [B] predicted class number (continuous, ≈ integer).
            extra: Dict with blob_logits, blob_onehot, entropy_loss, etc.
        """
        blob_features = batch_data.blob_features
        blob_batch = batch_data.blob_batch

        # Pad to [B, K, D] and get mask [B, K]
        padded_features, mask = self._prepare_mil_batch(
            blob_features, blob_batch, self.num_blobs_per_protein
        )

        # Override mask with seed validity if available (from BioBlobsPartitioner)
        seed_valid = getattr(batch_data, "blob_seed_valid_per_graph", None)
        if seed_valid is not None:
            mask = seed_valid

        B, K, D = padded_features.shape

        # Step 1: Per-blob classification
        blob_logits = self.classifier(padded_features)  # [B, K, C]

        # Step 2: Gumbel-Softmax commitment (hard in forward, soft in backward)
        blob_onehot = F.gumbel_softmax(
            blob_logits, tau=self.tau_gumbel, hard=True, dim=-1
        )  # [B, K, C]

        # Zero out invalid (padded) blobs
        blob_onehot = blob_onehot * mask.unsqueeze(-1).float()

        # Step 3: Convert one-hot to class number
        blob_class = (blob_onehot * self.class_indices).sum(dim=-1)  # [B, K]

        # Step 4: LogSumExp over blobs (smooth max), masked
        protein_class = self._masked_logsumexp(
            blob_class, mask, tau=self.tau_lse
        )  # [B]

        # Compute entropy penalty on blob-level predictions
        blob_probs = F.softmax(blob_logits, dim=-1)  # [B, K, C]
        blob_entropy = -(blob_probs * (blob_probs + 1e-8).log()).sum(dim=-1)  # [B, K]
        # Average entropy over valid blobs only
        valid_count = mask.float().sum(dim=-1).clamp(min=1.0)  # [B]
        mean_entropy = (blob_entropy * mask.float()).sum(dim=-1) / valid_count  # [B]
        entropy_loss = self.lambda_entropy * mean_entropy.mean()

        # Package outputs
        extra = {
            "blob_logits": blob_logits,
            "blob_onehot": blob_onehot,
            "blob_class_numbers": blob_class,
            "blob_entropy": blob_entropy,
            "entropy_loss": entropy_loss,
            "blob_mask": mask,
            "instance_mil": True,  # flag for training loop
        }

        if seed_valid is not None:
            extra["num_blobs_per_protein"] = seed_valid.sum(dim=-1)
        else:
            batch_size = int(blob_batch.max().item()) + 1
            extra["num_blobs_per_protein"] = torch.bincount(
                blob_batch, minlength=batch_size
            )

        return protein_class, extra

    def _masked_logsumexp(
        self,
        values: torch.Tensor,
        mask: torch.Tensor,
        tau: float,
    ) -> torch.Tensor:
        """
        LogSumExp over dim=-1 with masking. Approximates max.

        Args:
            values: [B, K] blob class numbers.
            mask: [B, K] boolean mask (True = valid).
            tau: Temperature (higher = harder max).

        Returns:
            result: [B] smooth max over valid entries.
        """
        # Set masked positions to -inf so they don't contribute to LSE
        fill_value = torch.finfo(values.dtype).min
        masked_values = values.masked_fill(~mask, fill_value)

        # LSE: (1/τ) * log(Σ exp(τ * x))
        scaled = tau * masked_values
        result = torch.logsumexp(scaled, dim=-1) / tau

        return result

    def _has_regular_blob_layout(
        self,
        blob_batch: torch.Tensor,
        batch_size: int,
        num_blobs_per_protein: int,
    ) -> bool:
        expected_total = batch_size * num_blobs_per_protein
        if blob_batch.numel() != expected_total:
            return False
        expected = torch.arange(
            batch_size, device=blob_batch.device, dtype=blob_batch.dtype
        ).repeat_interleave(num_blobs_per_protein)
        return torch.equal(blob_batch, expected)

    def _prepare_mil_batch(
        self,
        blob_features: torch.Tensor,
        blob_batch: torch.Tensor,
        num_blobs_per_protein: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Pad variable-length blob features to [B, K, D] with mask.

        Reuses the same logic as MILDecoder._prepare_mil_batch.
        """
        device = blob_features.device
        batch_size = int(blob_batch.max().item()) + 1
        num_blobs = torch.bincount(blob_batch, minlength=batch_size)

        if num_blobs_per_protein is None:
            num_blobs_per_protein = int(num_blobs.max().item())

        D = blob_features.shape[-1]

        # Fast path: regular layout
        if self._has_regular_blob_layout(
            blob_batch, batch_size, num_blobs_per_protein
        ):
            padded = blob_features.reshape(batch_size, num_blobs_per_protein, D)
            mask = torch.ones(
                batch_size, num_blobs_per_protein,
                dtype=torch.bool, device=device,
            )
            return padded, mask

        # General path: sort and scatter
        sort_idx = torch.argsort(blob_batch, stable=True)
        sorted_batch = blob_batch[sort_idx]
        sorted_features = blob_features[sort_idx]
        start_offsets = num_blobs.cumsum(dim=0) - num_blobs
        local_positions = (
            torch.arange(sorted_batch.numel(), device=device)
            - start_offsets[sorted_batch]
        )

        padded = torch.zeros(
            batch_size, num_blobs_per_protein, D, device=device
        )
        max_positions = torch.arange(
            num_blobs_per_protein, device=device
        ).unsqueeze(0)
        clipped_counts = num_blobs.clamp(max=num_blobs_per_protein).unsqueeze(1)
        mask = max_positions < clipped_counts

        valid_positions = local_positions < num_blobs_per_protein
        padded[
            sorted_batch[valid_positions],
            local_positions[valid_positions],
        ] = sorted_features[valid_positions]

        return padded, mask

    def get_output_dim(self) -> int:
        return self.num_classes
