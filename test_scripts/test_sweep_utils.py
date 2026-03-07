"""Tests for sweep best-run selection and export helpers."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from bioblobs.training.sweep_utils import export_best_run_bundle, select_best_sweep_run


def _fake_run(
    *,
    run_id: str,
    state: str = "finished",
    best_val_acc: float | None = None,
    best_val_loss: float | None = None,
    updated_at: str = "2026-03-06T10:00:00+00:00",
    resolved_cfg: dict | None = None,
):
    return SimpleNamespace(
        id=run_id,
        name=f"run-{run_id}",
        state=state,
        updatedAt=updated_at,
        path=["entity", "BioBlobs", run_id],
        summary={
            "best_val_acc": best_val_acc,
            "best_val_loss": best_val_loss,
            "test_acc": 0.8,
            "test_loss": 0.2,
        },
        config={
            "resolved_cfg": resolved_cfg
            or {
                "datasets": {"dataset_name": "ec", "split": "random"},
                "encoders": {"name": "gvp", "num_layers": 3, "drop_rate": 0.1},
                "decoders": {"drop_rate": 0.1},
                "training": {"lr": 1e-3, "batch_size": 64},
                "wandb": {"project_name": "BioBlobs"},
            }
        },
    )


def test_select_best_sweep_run_ignores_unfinished_and_breaks_ties():
    unfinished = _fake_run(run_id="pending", state="running", best_val_acc=0.99, best_val_loss=0.1)
    worse_loss = _fake_run(run_id="a", best_val_acc=0.88, best_val_loss=0.45)
    better_loss = _fake_run(run_id="b", best_val_acc=0.88, best_val_loss=0.40)
    newer_tie = _fake_run(
        run_id="c",
        best_val_acc=0.88,
        best_val_loss=0.40,
        updated_at="2026-03-06T11:00:00+00:00",
    )
    missing_metric = _fake_run(run_id="missing", best_val_acc=None, best_val_loss=0.2)

    selected = select_best_sweep_run(
        [unfinished, worse_loss, better_loss, newer_tie, missing_metric]
    )

    assert selected.id == "c"


def test_export_best_run_bundle_writes_config_and_metadata(tmp_path: Path):
    run = _fake_run(run_id="best", best_val_acc=0.88, best_val_loss=0.31)

    paths = export_best_run_bundle(run, tmp_path)

    config_path = Path(paths["best_config_path"])
    metadata_path = Path(paths["best_run_metadata_path"])
    assert config_path.exists()
    assert metadata_path.exists()

    with config_path.open("r", encoding="utf-8") as handle:
        config_payload = yaml.safe_load(handle)
    with metadata_path.open("r", encoding="utf-8") as handle:
        metadata_payload = json.load(handle)

    assert config_payload["encoders"]["name"] == "gvp"
    assert metadata_payload["run_id"] == "best"
    assert metadata_payload["best_val_acc"] == pytest.approx(0.88)
