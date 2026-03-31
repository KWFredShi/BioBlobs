"""
Per-protein robustness metrics comparing blob assignments across two seeds.

Each public function takes two per-protein JSON exports (and optionally a
pre-computed BlobMatching) and returns a flat dict of metric values suitable
for row-wise aggregation into a pandas DataFrame.
"""

from __future__ import annotations

import math
from typing import Dict, Optional

import numpy as np
from scipy.stats import kendalltau, spearmanr
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from .matching import (
    BlobMatching,
    build_hard_partition_vector,
    hungarian_match_blobs,
)


def _ensure_matching(
    export_a: dict,
    export_b: dict,
    matching: Optional[BlobMatching],
) -> BlobMatching:
    if matching is not None:
        return matching
    return hungarian_match_blobs(export_a, export_b)


def _blob_attention_map(export: dict) -> Dict[int, float]:
    """Map blob_index -> attention weight from an export's blob records."""
    return {b["blob_index"]: float(b["attention"]) for b in export["blobs"]}


def _blob_residue_set_map(export: dict) -> Dict[int, set]:
    """Map blob_index -> set of residue_indices from an export's blob records."""
    return {b["blob_index"]: set(b["residue_indices"]) for b in export["blobs"]}


def _blob_size_map(export: dict) -> Dict[int, int]:
    """Map blob_index -> blob size from an export's blob records."""
    return {b["blob_index"]: int(b["size"]) for b in export["blobs"]}


# ── P0: Prediction Agreement ──────────────────────────────────────────────


def compute_prediction_agreement(
    export_a: dict,
    export_b: dict,
) -> Dict[str, float]:
    """Compare predicted labels between two seed exports for one protein.

    Returns dict with keys: pred_agree, confidence_a, confidence_b,
    confidence_diff, pred_label_a, pred_label_b, true_label_index.
    """
    pred_a = export_a["prediction"]["pred_label_index"]
    pred_b = export_b["prediction"]["pred_label_index"]
    conf_a = float(export_a["prediction"]["confidence"])
    conf_b = float(export_b["prediction"]["confidence"])
    true_label = export_a["prediction"]["true_label_index"]

    return {
        "pred_agree": 1.0 if pred_a == pred_b else 0.0,
        "confidence_a": conf_a,
        "confidence_b": conf_b,
        "confidence_diff": abs(conf_a - conf_b),
        "pred_label_a": float(pred_a),
        "pred_label_b": float(pred_b),
        "true_label_index": float(true_label) if true_label is not None else float("nan"),
    }


# ── P0: Blob Assignment Similarity ────────────────────────────────────────


def compute_partition_similarity(
    export_a: dict,
    export_b: dict,
    matching: Optional[BlobMatching] = None,
) -> Dict[str, float]:
    """NMI and ARI between hard partition vectors.

    Residues unassigned (-1) in either seed are excluded from the
    NMI/ARI computation.

    Returns dict with keys: nmi, ari, num_blobs_a, num_blobs_b,
    num_valid_residues, fraction_assigned_both.
    """
    matching = _ensure_matching(export_a, export_b, matching)
    hard_a = build_hard_partition_vector(export_a)
    hard_b = build_hard_partition_vector(export_b)

    # Relabel seed B's partitions via the matching so that matched blob
    # pairs share the same local index.  This doesn't affect NMI (which is
    # permutation-invariant) but makes the labels interpretable.
    active_a = export_a["active_blob_indices"]
    active_b = export_b["active_blob_indices"]
    global_b_to_local_b = {int(g): loc for loc, g in enumerate(active_b)}
    # Build mapping: local_b_label -> local_a_label for matched pairs
    relabel_map: Dict[int, int] = {}
    global_a_to_local_a = {int(g): loc for loc, g in enumerate(active_a)}
    for ga, gb in zip(matching.seed_a_blob_indices, matching.seed_b_blob_indices):
        local_b = global_b_to_local_b.get(int(gb))
        local_a = global_a_to_local_a.get(int(ga))
        if local_b is not None and local_a is not None:
            relabel_map[local_b] = local_a

    hard_b_aligned = np.full_like(hard_b, -1)
    for i, label in enumerate(hard_b):
        if int(label) in relabel_map:
            hard_b_aligned[i] = relabel_map[int(label)]
        elif int(label) >= 0:
            # Unmatched blob in B -- give it a unique label beyond K_a
            hard_b_aligned[i] = len(active_a) + int(label)

    # Exclude residues unassigned in either seed
    both_assigned = (hard_a >= 0) & (hard_b_aligned >= 0)
    n_both = int(both_assigned.sum())
    n_valid = len(hard_a)
    frac = n_both / max(n_valid, 1)

    if n_both < 2:
        nmi_val = float("nan")
        ari_val = float("nan")
    else:
        nmi_val = float(normalized_mutual_info_score(hard_a[both_assigned], hard_b_aligned[both_assigned]))
        ari_val = float(adjusted_rand_score(hard_a[both_assigned], hard_b_aligned[both_assigned]))

    return {
        "nmi": nmi_val,
        "ari": ari_val,
        "num_blobs_a": len(active_a),
        "num_blobs_b": len(active_b),
        "num_valid_residues": n_valid,
        "fraction_assigned_both": frac,
    }


# ── P1: Attention Ranking Consistency ─────────────────────────────────────


def compute_attention_rank_correlation(
    export_a: dict,
    export_b: dict,
    matching: Optional[BlobMatching] = None,
) -> Dict[str, float]:
    """Spearman and Kendall rank correlation of matched blob attentions.

    Returns NaN for correlation values when fewer than 2 blobs are matched.

    Returns dict with keys: spearman_rho, spearman_pvalue, kendall_tau,
    kendall_pvalue, top1_agree, num_matched_blobs, attention_mae.
    """
    matching = _ensure_matching(export_a, export_b, matching)
    attn_a = _blob_attention_map(export_a)
    attn_b = _blob_attention_map(export_b)

    num_matched = len(matching.seed_a_blob_indices)
    if num_matched == 0:
        return {
            "spearman_rho": float("nan"),
            "spearman_pvalue": float("nan"),
            "kendall_tau": float("nan"),
            "kendall_pvalue": float("nan"),
            "top1_agree": float("nan"),
            "num_matched_blobs": 0,
            "attention_mae": float("nan"),
        }

    weights_a = np.array(
        [attn_a.get(int(idx), 0.0) for idx in matching.seed_a_blob_indices]
    )
    weights_b = np.array(
        [attn_b.get(int(idx), 0.0) for idx in matching.seed_b_blob_indices]
    )

    mae = float(np.abs(weights_a - weights_b).mean())

    if num_matched < 2 or weights_a.std() == 0 or weights_b.std() == 0:
        rho = float("nan")
        rho_p = float("nan")
        tau = float("nan")
        tau_p = float("nan")
    else:
        rho_result = spearmanr(weights_a, weights_b)
        rho = float(rho_result.statistic)
        rho_p = float(rho_result.pvalue)
        tau_result = kendalltau(weights_a, weights_b)
        tau = float(tau_result.statistic)
        tau_p = float(tau_result.pvalue)

    # Top-1 agreement: does the highest-attention blob in seed A map to the
    # highest-attention blob in seed B (after matching)?
    top1_a_idx = int(matching.seed_a_blob_indices[np.argmax(weights_a)])
    # Find the global blob index with highest attention in seed A
    all_attn_a = _blob_attention_map(export_a)
    all_attn_b = _blob_attention_map(export_b)
    best_global_a = max(all_attn_a, key=all_attn_a.get)
    best_global_b = max(all_attn_b, key=all_attn_b.get)
    # Check if the matched partner of best_global_a is best_global_b
    match_dict_a_to_b = dict(
        zip(matching.seed_a_blob_indices.tolist(), matching.seed_b_blob_indices.tolist())
    )
    matched_partner = match_dict_a_to_b.get(best_global_a)
    top1_agree = 1.0 if matched_partner == best_global_b else 0.0

    return {
        "spearman_rho": rho,
        "spearman_pvalue": rho_p,
        "kendall_tau": tau,
        "kendall_pvalue": tau_p,
        "top1_agree": top1_agree,
        "num_matched_blobs": num_matched,
        "attention_mae": mae,
    }


# ── P2: Seed Residue Overlap ─────────────────────────────────────────────


def compute_seed_residue_overlap(
    export_a: dict,
    export_b: dict,
    matching: Optional[BlobMatching] = None,
) -> Dict[str, float]:
    """Hard Jaccard of residue sets for each matched blob pair.

    Returns dict with keys: mean_jaccard, min_jaccard, max_jaccard.
    """
    matching = _ensure_matching(export_a, export_b, matching)
    res_a = _blob_residue_set_map(export_a)
    res_b = _blob_residue_set_map(export_b)

    jaccards = []
    for ga, gb in zip(matching.seed_a_blob_indices, matching.seed_b_blob_indices):
        set_a = res_a.get(int(ga), set())
        set_b = res_b.get(int(gb), set())
        union = set_a | set_b
        if len(union) == 0:
            jaccards.append(0.0)
        else:
            jaccards.append(len(set_a & set_b) / len(union))

    if not jaccards:
        return {
            "mean_jaccard": float("nan"),
            "min_jaccard": float("nan"),
            "max_jaccard": float("nan"),
        }

    return {
        "mean_jaccard": float(np.mean(jaccards)),
        "min_jaccard": float(np.min(jaccards)),
        "max_jaccard": float(np.max(jaccards)),
    }


# ── P2: Blob Geometry Consistency ─────────────────────────────────────────


def compute_blob_geometry_consistency(
    export_a: dict,
    export_b: dict,
    matching: Optional[BlobMatching] = None,
) -> Dict[str, float]:
    """Size similarity of matched blob pairs.

    Returns dict with keys: size_correlation, mean_size_ratio.
    """
    matching = _ensure_matching(export_a, export_b, matching)
    size_a = _blob_size_map(export_a)
    size_b = _blob_size_map(export_b)

    sizes_a = []
    sizes_b = []
    ratios = []
    for ga, gb in zip(matching.seed_a_blob_indices, matching.seed_b_blob_indices):
        sa = size_a.get(int(ga), 0)
        sb = size_b.get(int(gb), 0)
        sizes_a.append(sa)
        sizes_b.append(sb)
        mx = max(sa, sb)
        if mx > 0:
            ratios.append(min(sa, sb) / mx)

    if len(sizes_a) < 2:
        corr = float("nan")
    else:
        arr_a = np.array(sizes_a, dtype=np.float64)
        arr_b = np.array(sizes_b, dtype=np.float64)
        if arr_a.std() == 0 or arr_b.std() == 0:
            corr = float("nan")
        else:
            corr = float(np.corrcoef(arr_a, arr_b)[0, 1])

    return {
        "size_correlation": corr,
        "mean_size_ratio": float(np.mean(ratios)) if ratios else float("nan"),
    }


# ── Composite ─────────────────────────────────────────────────────────────


def compute_all_pairwise_metrics(
    export_a: dict,
    export_b: dict,
) -> Dict[str, float]:
    """Compute all metrics for a single protein pair.

    Runs Hungarian matching once, then passes it to all metric functions.
    Returns a flat dict suitable for one DataFrame row.
    """
    matching = hungarian_match_blobs(export_a, export_b)

    result: Dict[str, float] = {"protein_id": export_a["protein_id"]}
    result.update(compute_prediction_agreement(export_a, export_b))
    result.update(compute_partition_similarity(export_a, export_b, matching))
    result.update(compute_attention_rank_correlation(export_a, export_b, matching))
    result.update(compute_seed_residue_overlap(export_a, export_b, matching))
    result.update(compute_blob_geometry_consistency(export_a, export_b, matching))
    return result
