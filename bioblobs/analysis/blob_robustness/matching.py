"""
Hungarian matching of blob assignments across two seed exports.

This module aligns blob indices between two independent model runs of the same
protein so that downstream metrics (NMI, attention correlation, etc.) compare
the correct blob pairs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass(frozen=True)
class BlobMatching:
    """Result of Hungarian matching between two seed exports for one protein.

    Attributes:
        protein_id: The protein identifier.
        seed_a_blob_indices: Blob indices from seed A that were matched.
        seed_b_blob_indices: Corresponding blob indices from seed B.
        cost_matrix: The full (K_a, K_b) fuzzy-Jaccard cost matrix.
        num_unmatched_a: Blobs in seed A with no match.
        num_unmatched_b: Blobs in seed B with no match.
    """

    protein_id: str
    seed_a_blob_indices: np.ndarray  # (M,) int
    seed_b_blob_indices: np.ndarray  # (M,) int
    cost_matrix: np.ndarray  # (K_a, K_b) float
    num_unmatched_a: int
    num_unmatched_b: int


def build_soft_assignment_matrix(export: dict) -> np.ndarray:
    """Extract the (N_valid, K_active) soft assignment matrix from an export.

    The export's ``assignment_matrix`` has shape (N_valid, K_total) where
    K_total may include inactive blob columns.  This function selects only
    the columns corresponding to ``active_blob_indices``.

    Returns:
        np.ndarray of shape (N_valid, K_active).
    """
    full_matrix = np.asarray(export["assignment_matrix"], dtype=np.float64)
    active_indices = export["active_blob_indices"]
    if len(active_indices) == 0:
        return np.empty((full_matrix.shape[0], 0), dtype=np.float64)
    return full_matrix[:, active_indices]


def build_hard_partition_vector(export: dict) -> np.ndarray:
    """Convert hard blob assignments to 0-indexed local labels.

    Maps each valid residue to a local blob label in {0, ..., K_active-1}
    using ``hard_blob_index_per_valid_residue`` and ``active_blob_indices``.
    Residues with blob index -1 (unassigned) keep label -1.

    Returns:
        np.ndarray of shape (N_valid,), dtype int.
    """
    raw = np.asarray(export["hard_blob_index_per_valid_residue"], dtype=np.int64)
    active_indices = export["active_blob_indices"]
    global_to_local = {int(g): loc for loc, g in enumerate(active_indices)}

    labels = np.full_like(raw, -1)
    for i, blob_idx in enumerate(raw):
        if int(blob_idx) in global_to_local:
            labels[i] = global_to_local[int(blob_idx)]
    return labels


def _build_overlap_cost_matrix(
    soft_a: np.ndarray,
    soft_b: np.ndarray,
) -> np.ndarray:
    """Compute the (K_a, K_b) cost matrix for Hungarian matching.

    Cost(i, j) = 1 - fuzzy_jaccard(soft_a[:, i], soft_b[:, j]) where
    fuzzy_jaccard uses element-wise min/max (generalised Jaccard for
    non-negative vectors).

    When both columns are all-zero the cost is 1.0 (maximum dissimilarity).
    """
    k_a = soft_a.shape[1]
    k_b = soft_b.shape[1]
    cost = np.ones((k_a, k_b), dtype=np.float64)

    for i in range(k_a):
        col_a = soft_a[:, i]
        for j in range(k_b):
            col_b = soft_b[:, j]
            min_sum = np.minimum(col_a, col_b).sum()
            max_sum = np.maximum(col_a, col_b).sum()
            if max_sum > 0:
                cost[i, j] = 1.0 - min_sum / max_sum
    return cost


def hungarian_match_blobs(
    export_a: dict,
    export_b: dict,
) -> BlobMatching:
    """Match blobs between two seed exports of the same protein.

    Uses the Hungarian algorithm on a fuzzy-Jaccard cost matrix built from
    the soft assignment matrices.  The smaller blob set is always fully
    matched.

    Args:
        export_a: Per-protein JSON export from seed A.
        export_b: Per-protein JSON export from seed B.

    Returns:
        BlobMatching dataclass with the optimal alignment.

    Raises:
        ValueError: If protein IDs differ or valid residue counts differ.
    """
    pid_a = export_a["protein_id"]
    pid_b = export_b["protein_id"]
    if pid_a != pid_b:
        raise ValueError(
            f"Cannot match blobs across different proteins: {pid_a!r} vs {pid_b!r}"
        )

    n_valid_a = len(export_a["residues"]["valid_residue_indices"])
    n_valid_b = len(export_b["residues"]["valid_residue_indices"])
    if n_valid_a != n_valid_b:
        raise ValueError(
            f"Protein {pid_a}: valid residue count mismatch ({n_valid_a} vs {n_valid_b})"
        )

    soft_a = build_soft_assignment_matrix(export_a)
    soft_b = build_soft_assignment_matrix(export_b)
    k_a = soft_a.shape[1]
    k_b = soft_b.shape[1]

    # Edge case: one or both seeds have no active blobs
    if k_a == 0 or k_b == 0:
        return BlobMatching(
            protein_id=pid_a,
            seed_a_blob_indices=np.array([], dtype=np.int64),
            seed_b_blob_indices=np.array([], dtype=np.int64),
            cost_matrix=np.empty((k_a, k_b), dtype=np.float64),
            num_unmatched_a=k_a,
            num_unmatched_b=k_b,
        )

    cost = _build_overlap_cost_matrix(soft_a, soft_b)
    row_ind, col_ind = linear_sum_assignment(cost)

    active_a = export_a["active_blob_indices"]
    active_b = export_b["active_blob_indices"]

    matched_a = np.array([active_a[r] for r in row_ind], dtype=np.int64)
    matched_b = np.array([active_b[c] for c in col_ind], dtype=np.int64)
    num_matched = len(row_ind)

    return BlobMatching(
        protein_id=pid_a,
        seed_a_blob_indices=matched_a,
        seed_b_blob_indices=matched_b,
        cost_matrix=cost,
        num_unmatched_a=k_a - num_matched,
        num_unmatched_b=k_b - num_matched,
    )
