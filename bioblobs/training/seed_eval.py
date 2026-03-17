"""Helpers for fixed-seed baseline evaluation."""

from __future__ import annotations

import csv
import statistics
from pathlib import Path
from typing import Any

from omegaconf import DictConfig

from bioblobs.experiments import (
    build_seed_eval_output_dir,
    derive_experiment_id,
    partitioner_slug_from_cfg,
    sanitize_path_component,
)
from .baseline_runner import ensure_output_dir, save_json


def fixed_seed_list(num_runs: int) -> list[int]:
    """Return the fixed seed pool used by the baseline seed-eval workflow."""
    if num_runs not in (1, 2, 3):
        raise ValueError("num_runs must be one of 1, 2, or 3.")
    return [0, 1, 2][:num_runs]


def build_seed_group(cfg: DictConfig, sweep_id: str) -> str:
    """Construct a deterministic W&B group for seed-eval runs."""
    sweep_slug = sanitize_path_component(sweep_id)
    experiment_id = derive_experiment_id(cfg)
    if partitioner_slug_from_cfg(cfg) == "none":
        return f"seed_eval_{experiment_id}_{sweep_slug}"
    return f"seed_eval_{experiment_id}_{sweep_slug}"


def _mean(values: list[float]) -> float:
    return statistics.mean(values) if values else 0.0


def _std(values: list[float]) -> float:
    if len(values) <= 1:
        return 0.0
    return statistics.stdev(values)


def aggregate_seed_metrics(
    results: list[dict[str, Any]],
    *,
    best_metric_key: str = "best_val_acc",
    test_metric_key: str = "test_acc",
) -> dict[str, float | str]:
    """Compute mean/std aggregates for the tracked validation and test metrics."""
    best_val_metrics = [float(result[best_metric_key]) for result in results]
    test_primary_metrics = [float(result[test_metric_key]) for result in results]
    test_losses = [float(result["test_loss"]) for result in results]

    aggregate: dict[str, float | str] = {
        "best_val_metric_name": best_metric_key,
        "best_val_metric_mean": _mean(best_val_metrics),
        "best_val_metric_std": _std(best_val_metrics),
        "test_primary_metric_name": test_metric_key,
        "test_primary_metric_mean": _mean(test_primary_metrics),
        "test_primary_metric_std": _std(test_primary_metrics),
        "test_loss_mean": _mean(test_losses),
        "test_loss_std": _std(test_losses),
    }
    aggregate[f"{best_metric_key}_mean"] = aggregate["best_val_metric_mean"]
    aggregate[f"{best_metric_key}_std"] = aggregate["best_val_metric_std"]
    aggregate[f"{test_metric_key}_mean"] = aggregate["test_primary_metric_mean"]
    aggregate[f"{test_metric_key}_std"] = aggregate["test_primary_metric_std"]
    return aggregate


def seed_eval_output_dir(base_dir: str | Path, cfg: DictConfig, sweep_id: str) -> Path:
    """Create the output directory for a multi-seed evaluation batch."""
    return ensure_output_dir(
        build_seed_eval_output_dir(base_dir, cfg, sweep_id=sweep_id)
    )


def write_seed_summary_csv(
    output_dir: str | Path,
    results: list[dict[str, Any]],
    aggregate: dict[str, float | str],
) -> Path:
    """Write per-seed rows plus aggregate mean/std rows."""
    output_dir = ensure_output_dir(output_dir)
    csv_path = Path(output_dir) / "summary.csv"
    fieldnames = [
        "seed",
        "output_dir",
        "best_checkpoint_path",
        "best_val_metric_name",
        "best_val_metric",
        "best_val_loss",
        "test_primary_metric_name",
        "test_primary_metric",
        "test_loss",
    ]

    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            writer.writerow(
                {
                    "seed": result["seed"],
                    "output_dir": result["output_dir"],
                    "best_checkpoint_path": result["best_checkpoint_path"],
                    "best_val_metric_name": result["best_val_metric_name"],
                    "best_val_metric": result["best_val_metric"],
                    "best_val_loss": result["best_val_loss"],
                    "test_primary_metric_name": result["test_primary_metric_name"],
                    "test_primary_metric": result["test_primary_metric"],
                    "test_loss": result["test_loss"],
                }
            )
        writer.writerow(
            {
                "seed": "mean",
                "best_val_metric_name": aggregate["best_val_metric_name"],
                "best_val_metric": aggregate["best_val_metric_mean"],
                "test_primary_metric_name": aggregate["test_primary_metric_name"],
                "test_primary_metric": aggregate["test_primary_metric_mean"],
                "test_loss": aggregate["test_loss_mean"],
            }
        )
        writer.writerow(
            {
                "seed": "std",
                "best_val_metric_name": aggregate["best_val_metric_name"],
                "best_val_metric": aggregate["best_val_metric_std"],
                "test_primary_metric_name": aggregate["test_primary_metric_name"],
                "test_primary_metric": aggregate["test_primary_metric_std"],
                "test_loss": aggregate["test_loss_std"],
            }
        )
    return csv_path


def write_seed_summary_json(
    output_dir: str | Path,
    payload: dict[str, Any],
) -> Path:
    """Persist the multi-seed evaluation summary payload."""
    output_dir = ensure_output_dir(output_dir)
    return save_json(payload, Path(output_dir) / "summary.json")
