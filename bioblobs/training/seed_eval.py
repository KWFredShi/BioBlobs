"""Helpers for fixed-seed baseline evaluation."""

from __future__ import annotations

import csv
import statistics
from pathlib import Path
from typing import Any

from omegaconf import DictConfig

from .baseline_runner import ensure_output_dir, sanitize_path_component, save_json


def fixed_seed_list(num_runs: int) -> list[int]:
    """Return the fixed seed pool used by the baseline seed-eval workflow."""
    if num_runs not in (1, 2, 3):
        raise ValueError("num_runs must be one of 1, 2, or 3.")
    return [0, 1, 2][:num_runs]


def build_seed_group(cfg: DictConfig, sweep_id: str) -> str:
    """Construct a deterministic W&B group for seed-eval runs."""
    sweep_slug = sanitize_path_component(sweep_id)
    return (
        f"seed_eval_{cfg.datasets.dataset_name}_"
        f"{cfg.datasets.split}_{cfg.encoders.name}_{sweep_slug}"
    )


def _mean(values: list[float]) -> float:
    return statistics.mean(values) if values else 0.0


def _std(values: list[float]) -> float:
    if len(values) <= 1:
        return 0.0
    return statistics.stdev(values)


def aggregate_seed_metrics(results: list[dict[str, Any]]) -> dict[str, float]:
    """Compute mean/std aggregates for the tracked validation and test metrics."""
    best_val_accs = [float(result["best_val_acc"]) for result in results]
    test_accs = [float(result["test_acc"]) for result in results]
    test_losses = [float(result["test_loss"]) for result in results]

    return {
        "best_val_acc_mean": _mean(best_val_accs),
        "best_val_acc_std": _std(best_val_accs),
        "test_acc_mean": _mean(test_accs),
        "test_acc_std": _std(test_accs),
        "test_loss_mean": _mean(test_losses),
        "test_loss_std": _std(test_losses),
    }


def seed_eval_output_dir(base_dir: str | Path, experiment_id: str, sweep_id: str) -> Path:
    """Create the output directory for a multi-seed evaluation batch."""
    return ensure_output_dir(
        Path(base_dir)
        / sanitize_path_component(experiment_id)
        / sanitize_path_component(sweep_id)
    )


def write_seed_summary_csv(output_dir: str | Path, results: list[dict[str, Any]], aggregate: dict[str, float]) -> Path:
    """Write per-seed rows plus aggregate mean/std rows."""
    output_dir = ensure_output_dir(output_dir)
    csv_path = Path(output_dir) / "summary.csv"
    fieldnames = [
        "seed",
        "output_dir",
        "best_checkpoint_path",
        "best_val_acc",
        "best_val_loss",
        "test_acc",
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
                    "best_val_acc": result["best_val_acc"],
                    "best_val_loss": result["best_val_loss"],
                    "test_acc": result["test_acc"],
                    "test_loss": result["test_loss"],
                }
            )
        writer.writerow(
            {
                "seed": "mean",
                "best_val_acc": aggregate["best_val_acc_mean"],
                "test_acc": aggregate["test_acc_mean"],
                "test_loss": aggregate["test_loss_mean"],
            }
        )
        writer.writerow(
            {
                "seed": "std",
                "best_val_acc": aggregate["best_val_acc_std"],
                "test_acc": aggregate["test_acc_std"],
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
