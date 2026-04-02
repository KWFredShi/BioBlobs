"""
Dataset-level robustness analysis pipeline.

Loads per-protein interpretability exports from multiple seed runs, computes
pairwise metrics across all seed pairs, and writes aggregated outputs.
"""

from __future__ import annotations

import csv
import json
import math
import statistics
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from bioblobs.analysis.blob_viewer import load_protein_export

from .metrics import compute_all_pairwise_metrics


def load_seed_exports(
    export_dirs: Sequence[str],
    split: str,
) -> Dict[str, List[dict]]:
    """Load per-protein exports from multiple seed directories.

    Reads ``index.csv`` from each ``{export_dir}/{split}/`` directory, loads
    the corresponding JSON files, and groups them by protein_id.

    Args:
        export_dirs: Root export directories (one per seed).
        split: Dataset split to load (e.g. ``"train"``, ``"val"``).

    Returns:
        Dict mapping protein_id to a list of exports (one per seed that
        contains that protein).  List order matches ``export_dirs`` order.
    """
    protein_exports: Dict[str, List[Optional[dict]]] = {}
    seed_count = len(export_dirs)

    for seed_idx, export_dir in enumerate(export_dirs):
        index_path = Path(export_dir) / split / "index.csv"
        if not index_path.exists():
            raise FileNotFoundError(
                f"Index file not found: {index_path}. "
                f"Run export_dataset_interpretability first."
            )

        with open(index_path, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                pid = row["protein_id"]
                json_path = row["json_path"]
                if pid not in protein_exports:
                    protein_exports[pid] = [None] * seed_count
                protein_exports[pid][seed_idx] = load_protein_export(json_path)

    # Filter out Nones and keep only proteins with at least one export
    result: Dict[str, List[dict]] = {}
    for pid, exports in protein_exports.items():
        valid = [e for e in exports if e is not None]
        if valid:
            result[pid] = valid

    return result


def _identify_common_proteins(
    protein_exports: Dict[str, List[dict]],
    min_seeds: int = 2,
) -> List[str]:
    """Return protein_ids present in at least ``min_seeds`` exports."""
    return sorted(
        pid
        for pid, exports in protein_exports.items()
        if len(exports) >= min_seeds
    )


def compute_pairwise_robustness(
    protein_exports: Dict[str, List[dict]],
    seed_labels: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Compute all pairwise metrics for all shared proteins across seed pairs.

    For each protein present in >= 2 seeds, computes metrics for every
    (seed_i, seed_j) pair where i < j.

    Returns:
        DataFrame with one row per (protein_id, seed_pair) combination.
    """
    common_pids = _identify_common_proteins(protein_exports, min_seeds=2)
    if not common_pids:
        return pd.DataFrame()

    # Determine seed count from the first protein with max exports
    max_seeds = max(len(exports) for exports in protein_exports.values())
    if seed_labels is None:
        seed_labels = [f"seed_{i}" for i in range(max_seeds)]

    rows = []
    for pid in common_pids:
        exports = protein_exports[pid]
        n = len(exports)
        for i, j in combinations(range(n), 2):
            metrics = compute_all_pairwise_metrics(exports[i], exports[j])
            metrics["seed_a"] = seed_labels[i] if i < len(seed_labels) else f"seed_{i}"
            metrics["seed_b"] = seed_labels[j] if j < len(seed_labels) else f"seed_{j}"
            metrics["seed_pair"] = f"{metrics['seed_a']}_vs_{metrics['seed_b']}"
            rows.append(metrics)

    return pd.DataFrame(rows)


def compute_prediction_kappa(
    protein_exports: Dict[str, List[dict]],
    seed_labels: Optional[List[str]] = None,
) -> Dict[str, float]:
    """Cohen's kappa for prediction agreement across all seed pairs.

    This is a dataset-level metric: for each seed pair, it collects all
    predicted labels across proteins and computes Cohen's kappa.
    """
    common_pids = _identify_common_proteins(protein_exports, min_seeds=2)
    if not common_pids:
        return {"kappa_mean": float("nan"), "kappa_std": float("nan")}

    max_seeds = max(len(exports) for exports in protein_exports.values())
    if seed_labels is None:
        seed_labels = [f"seed_{i}" for i in range(max_seeds)]

    kappa_results: Dict[str, float] = {}
    kappa_values = []

    seed_indices = list(range(max_seeds))
    for i, j in combinations(seed_indices, 2):
        labels_i = []
        labels_j = []
        for pid in common_pids:
            exports = protein_exports[pid]
            if i < len(exports) and j < len(exports):
                labels_i.append(exports[i]["prediction"]["pred_label_index"])
                labels_j.append(exports[j]["prediction"]["pred_label_index"])

        if len(labels_i) >= 2:
            label_i = seed_labels[i] if i < len(seed_labels) else f"seed_{i}"
            label_j = seed_labels[j] if j < len(seed_labels) else f"seed_{j}"
            key = f"kappa_{label_i}_vs_{label_j}"
            try:
                kappa = float(cohen_kappa_score(labels_i, labels_j))
            except Exception:
                kappa = float("nan")
            kappa_results[key] = kappa
            if not math.isnan(kappa):
                kappa_values.append(kappa)

    kappa_results["kappa_mean"] = (
        statistics.mean(kappa_values) if kappa_values else float("nan")
    )
    kappa_results["kappa_std"] = (
        statistics.stdev(kappa_values) if len(kappa_values) > 1 else 0.0
    )
    return kappa_results


def aggregate_pairwise_metrics(
    per_protein_df: pd.DataFrame,
) -> Dict[str, Any]:
    """Aggregate per-protein metrics into dataset-level statistics.

    Computes mean, std, median, p25, p75 for each numeric metric column,
    both overall and per seed pair.
    """
    if per_protein_df.empty:
        return {
            "overall": {},
            "per_seed_pair": {},
            "num_proteins": 0,
            "num_seed_pairs": 0,
        }

    numeric_cols = per_protein_df.select_dtypes(include=[np.number]).columns.tolist()
    # Exclude columns that are identifiers/metadata rather than metrics
    exclude = {"pred_label_a", "pred_label_b", "true_label_index",
               "confidence_a", "confidence_b", "confidence_diff"}
    metric_cols = [c for c in numeric_cols if c not in exclude]

    def _summarize(df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
        summary = {}
        for col in metric_cols:
            vals = df[col].dropna()
            if vals.empty:
                summary[col] = {
                    "mean": float("nan"),
                    "std": float("nan"),
                    "median": float("nan"),
                    "p25": float("nan"),
                    "p75": float("nan"),
                }
            else:
                summary[col] = {
                    "mean": float(vals.mean()),
                    "std": float(vals.std()),
                    "median": float(vals.median()),
                    "p25": float(vals.quantile(0.25)),
                    "p75": float(vals.quantile(0.75)),
                }
        return summary

    overall = _summarize(per_protein_df)
    per_seed_pair = {}
    if "seed_pair" in per_protein_df.columns:
        for pair_label, group in per_protein_df.groupby("seed_pair"):
            per_seed_pair[str(pair_label)] = _summarize(group)

    num_proteins = per_protein_df["protein_id"].nunique() if "protein_id" in per_protein_df.columns else 0

    return {
        "overall": overall,
        "per_seed_pair": per_seed_pair,
        "num_proteins": num_proteins,
        "num_seed_pairs": len(per_seed_pair),
    }


def _to_serializable(obj: Any) -> Any:
    """Recursively convert numpy/pandas types to JSON-serializable Python types."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: _to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_serializable(v) for v in obj]
    return obj


def write_robustness_outputs(
    per_protein_df: pd.DataFrame,
    aggregate: Dict[str, Any],
    kappa_results: Dict[str, float],
    output_dir: str,
) -> Dict[str, str]:
    """Write all output files.

    Creates:
        per_protein_metrics.csv -- one row per (protein, seed_pair)
        aggregate_summary.json  -- dataset-level aggregates
        prediction_kappa.json   -- Cohen's kappa results
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    csv_path = out / "per_protein_metrics.csv"
    per_protein_df.to_csv(csv_path, index=False)

    summary_path = out / "aggregate_summary.json"
    combined = {
        "aggregate": _to_serializable(aggregate),
        "prediction_kappa": _to_serializable(kappa_results),
    }
    with open(summary_path, "w") as f:
        json.dump(combined, f, indent=2)

    kappa_path = out / "prediction_kappa.json"
    with open(kappa_path, "w") as f:
        json.dump(_to_serializable(kappa_results), f, indent=2)

    return {
        "per_protein_metrics": str(csv_path),
        "aggregate_summary": str(summary_path),
        "prediction_kappa": str(kappa_path),
    }


def run_robustness_analysis(
    export_dirs: Sequence[str],
    split: str,
    output_dir: str,
    seed_labels: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Top-level entry point for the robustness analysis pipeline.

    Loads exports, computes all metrics, aggregates, and writes outputs.

    Args:
        export_dirs: List of export root directories (one per seed run).
        split: Dataset split to analyze.
        output_dir: Directory for output files.
        seed_labels: Optional labels for each seed.

    Returns:
        Summary dict with aggregate statistics and output file paths.
    """
    if len(export_dirs) < 2:
        raise ValueError("At least 2 export directories are required.")

    if seed_labels is None:
        seed_labels = [f"seed_{i}" for i in range(len(export_dirs))]

    protein_exports = load_seed_exports(export_dirs, split)
    common_count = len(_identify_common_proteins(protein_exports, min_seeds=2))
    print(f"Loaded {len(protein_exports)} proteins, {common_count} shared across >= 2 seeds.")

    per_protein_df = compute_pairwise_robustness(protein_exports, seed_labels)
    kappa_results = compute_prediction_kappa(protein_exports, seed_labels)
    aggregate = aggregate_pairwise_metrics(per_protein_df)

    file_paths = write_robustness_outputs(
        per_protein_df, aggregate, kappa_results, output_dir
    )

    return {
        "num_proteins_total": len(protein_exports),
        "num_proteins_shared": common_count,
        "num_seed_pairs": aggregate["num_seed_pairs"],
        "aggregate": aggregate,
        "prediction_kappa": kappa_results,
        "output_files": file_paths,
    }
