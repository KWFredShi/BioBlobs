"""
Per-protein robustness metrics comparing blob assignments across two seeds.

Each public function takes two per-protein JSON exports and returns a flat
dict of metric values suitable for row-wise aggregation into a pandas
DataFrame.
"""

from __future__ import annotations

from typing import Dict



# ── Prediction Agreement ─────────────────────────────────────────────────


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


# ── Top-1 Blob Coverage Agreement ────────────────────────────────────────


def compute_top1_agreement(
    export_a: dict,
    export_b: dict,
) -> Dict[str, float]:
    """Jaccard similarity of the residue sets of the highest-attention blob
    in each seed.

    Returns dict with key: top1_jaccard.
    """
    def _top1_residues(export: dict) -> set:
        best = max(export["blobs"], key=lambda b: b["attention"])
        return set(best["residue_indices"])

    if not export_a["blobs"] or not export_b["blobs"]:
        return {"top1_jaccard": float("nan")}

    set_a = _top1_residues(export_a)
    set_b = _top1_residues(export_b)

    union = set_a | set_b
    if len(union) == 0:
        return {"top1_jaccard": float("nan")}

    return {"top1_jaccard": len(set_a & set_b) / len(union)}


# ── Top-K Composite Blob Jaccard ─────────────────────────────────────────


def _topk_residue_set(export: dict, k: int) -> set:
    """Union of residue sets from the top-k blobs by attention."""
    blobs_sorted = sorted(export["blobs"], key=lambda b: b["attention"], reverse=True)
    result: set = set()
    for b in blobs_sorted[:k]:
        result.update(b["residue_indices"])
    return result


def compute_composite_jaccard(
    export_a: dict,
    export_b: dict,
    top_k: int = 3,
) -> Dict[str, float]:
    """Jaccard similarity of composite blob residue sets across two seeds.

    Unions the residue sets of the top-k blobs (by attention) within each
    seed, then computes |A ∩ B| / |A ∪ B|.

    Args:
        top_k: Number of top blobs to include. Defaults to 3 (the minimum
            blob count across all sweep configurations).

    Returns dict with key: composite_jaccard.
    """
    if not export_a["blobs"] or not export_b["blobs"]:
        return {"composite_jaccard": float("nan")}

    set_a = _topk_residue_set(export_a, top_k)
    set_b = _topk_residue_set(export_b, top_k)

    union = set_a | set_b
    if len(union) == 0:
        return {"composite_jaccard": float("nan")}

    return {"composite_jaccard": len(set_a & set_b) / len(union)}


# ── Composite ────────────────────────────────────────────────────────────


def compute_all_pairwise_metrics(
    export_a: dict,
    export_b: dict,
) -> Dict[str, float]:
    """Compute all metrics for a single protein pair.

    Returns a flat dict suitable for one DataFrame row.
    """
    result: Dict[str, float] = {"protein_id": export_a["protein_id"]}
    result.update(compute_prediction_agreement(export_a, export_b))
    result.update(compute_top1_agreement(export_a, export_b))
    result.update(compute_composite_jaccard(export_a, export_b))
    return result
