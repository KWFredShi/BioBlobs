"""Utilities for W&B sweep integration and best-run export."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

from omegaconf import OmegaConf

from bioblobs.experiments import build_best_output_dir, sanitize_path_component
from .baseline_runner import ensure_output_dir, save_json


def _summary_get(run: Any, key: str) -> Any:
    summary = getattr(run, "summary", {}) or {}
    if hasattr(summary, "get"):
        return summary.get(key)
    return None


def _metric_as_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _timestamp_to_datetime(value: Any) -> datetime:
    if value is None:
        return datetime.min
    if isinstance(value, datetime):
        return value
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(value)
    if isinstance(value, str):
        normalized = value.replace("Z", "+00:00")
        try:
            return datetime.fromisoformat(normalized)
        except ValueError:
            return datetime.min
    return datetime.min


def _run_updated_at(run: Any) -> datetime:
    for attr in ("updatedAt", "updated_at", "heartbeatAt", "heartbeat_at", "createdAt", "created_at"):
        value = getattr(run, attr, None)
        parsed = _timestamp_to_datetime(value)
        if parsed != datetime.min:
            return parsed

    for key in ("_timestamp", "_runtime", "_updated_at"):
        value = _summary_get(run, key)
        parsed = _timestamp_to_datetime(value)
        if parsed != datetime.min:
            return parsed

    return datetime.min


def _run_path(run: Any) -> str:
    path = getattr(run, "path", None)
    if isinstance(path, (list, tuple)):
        return "/".join(str(part) for part in path)
    if isinstance(path, str):
        return path

    entity = getattr(run, "entity", None)
    project = getattr(run, "project", None)
    run_id = getattr(run, "id", None)
    pieces = [piece for piece in (entity, project, run_id) if piece]
    return "/".join(str(piece) for piece in pieces)


def resolved_config_from_run(run: Any) -> dict[str, Any]:
    """Extract the fully resolved config stored on a W&B run."""
    config = getattr(run, "config", {}) or {}
    resolved_cfg = config.get("resolved_cfg") or config.get("resolved_config")
    if isinstance(resolved_cfg, Mapping):
        return dict(resolved_cfg)

    return {
        str(key): value
        for key, value in config.items()
        if not str(key).startswith("_")
    }


def select_best_sweep_run(
    runs: list[Any],
    *,
    primary_metric: str = "best_val_acc",
    secondary_metric: str = "best_val_loss",
    primary_mode: str = "max",
) -> Any:
    """Select the best finished W&B run using validation metrics and a timestamp tie-breaker."""
    candidates: list[Any] = []
    for run in runs:
        if getattr(run, "state", None) != "finished":
            continue
        primary_value = _metric_as_float(_summary_get(run, primary_metric))
        if primary_value is None:
            continue
        candidates.append(run)

    if not candidates:
        raise ValueError("No finished sweep runs with the required validation metric were found.")

    primary_factor = 1.0 if primary_mode == "max" else -1.0
    secondary_factor = -1.0

    def sort_key(run: Any) -> tuple[float, float, datetime]:
        primary_value = _metric_as_float(_summary_get(run, primary_metric))
        secondary_value = _metric_as_float(_summary_get(run, secondary_metric))
        return (
            primary_factor
            * (primary_value if primary_value is not None else float("-inf")),
            secondary_factor
            * (secondary_value if secondary_value is not None else float("inf")),
            _run_updated_at(run),
        )

    return max(candidates, key=sort_key)


def resolve_best_sweep_run(
    api: Any,
    sweep_path: str,
    *,
    primary_metric: str = "best_val_acc",
    secondary_metric: str = "best_val_loss",
    primary_mode: str = "max",
) -> Any:
    """Fetch a W&B sweep and return the best run."""
    sweep = api.sweep(sweep_path)
    runs = list(getattr(sweep, "runs", []))
    if not runs:
        raise ValueError(f"Sweep {sweep_path!r} has no runs.")
    return select_best_sweep_run(
        runs,
        primary_metric=primary_metric,
        secondary_metric=secondary_metric,
        primary_mode=primary_mode,
    )


def build_best_config_export_dir(
    base_dir: str | Path,
    cfg,
    sweep_id: str,
) -> Path:
    """Create the local export directory for a selected sweep run."""
    return ensure_output_dir(build_best_output_dir(base_dir, cfg, sweep_id=sweep_id))


def export_best_run_bundle(
    run: Any,
    output_dir: str | Path,
) -> dict[str, str]:
    """Write the selected best config and metadata to disk."""
    output_dir = ensure_output_dir(output_dir)
    resolved_cfg = resolved_config_from_run(run)
    config_path = output_dir / "best_config.yaml"
    metadata_path = output_dir / "best_run_metadata.json"

    OmegaConf.save(OmegaConf.create(resolved_cfg), config_path)
    best_metric_name = None
    best_metric_value = None
    resolved_tasks = resolved_cfg.get("tasks") if isinstance(resolved_cfg, dict) else None
    if isinstance(resolved_tasks, Mapping):
        monitor_metric = resolved_tasks.get("monitor_metric")
        if monitor_metric:
            best_metric_name = f"best_{monitor_metric}"
            best_metric_value = _metric_as_float(_summary_get(run, best_metric_name))
    save_json(
        {
            "run_id": getattr(run, "id", None),
            "run_name": getattr(run, "name", None),
            "run_path": _run_path(run),
            "state": getattr(run, "state", None),
            "best_metric_name": best_metric_name,
            "best_metric_value": best_metric_value,
            "best_val_acc": _metric_as_float(_summary_get(run, "best_val_acc")),
            "best_val_loss": _metric_as_float(_summary_get(run, "best_val_loss")),
            "best_val_fmax": _metric_as_float(_summary_get(run, "best_val_fmax")),
            "test_acc": _metric_as_float(_summary_get(run, "test_acc")),
            "test_fmax": _metric_as_float(_summary_get(run, "test_fmax")),
            "test_loss": _metric_as_float(_summary_get(run, "test_loss")),
            "updated_at": _run_updated_at(run).isoformat(),
        },
        metadata_path,
    )
    return {
        "best_config_path": str(config_path),
        "best_run_metadata_path": str(metadata_path),
    }
