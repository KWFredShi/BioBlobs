"""Tests for task-specific metric helpers."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from bioblobs.fmax_metric import FMaxMetric
from bioblobs.training.task_metrics import (
    compute_multiclass_metrics,
    compute_multilabel_metrics,
)


def test_fmax_metric_matches_proteinshake_precision_semantics():
    metric = FMaxMetric()
    y_true = [[1, 0], [1, 0], [1, 0]]
    y_pred = [[0.9, 0.1], [0.8, 0.2], [0.4, 0.7]]

    stats = metric.best_stats(y_true, y_pred)

    assert metric.precision(y_true, y_pred, threshold=0.75) == pytest.approx(1.0)
    assert stats["threshold"] == pytest.approx(0.25)
    assert stats["precision"] == pytest.approx(5.0 / 6.0)
    assert stats["recall"] == pytest.approx(1.0)
    assert stats["fmax"] == pytest.approx(10.0 / 11.0)


def test_compute_multilabel_metrics_returns_fmax_bundle():
    metrics = compute_multilabel_metrics(
        y_true=[[1, 0], [1, 0], [1, 0]],
        logits=[[0.9, 0.1], [0.8, 0.2], [0.4, 0.7]],
    )

    assert metrics["fmax"] == pytest.approx(10.0 / 11.0)
    assert metrics["precision_at_fmax"] == pytest.approx(5.0 / 6.0)
    assert metrics["recall_at_fmax"] == pytest.approx(1.0)


def test_compute_multiclass_metrics_returns_full_multiclass_metric_bundle():
    metrics = compute_multiclass_metrics(
        y_true=[0, 1, 2, 2],
        logits=[
            [4.0, 1.0, 0.0],
            [0.2, 0.5, 0.3],
            [0.8, 0.1, 0.7],
            [0.1, 0.3, 0.9],
        ],
    )

    assert metrics["accuracy"] == pytest.approx(0.75)
    assert metrics["macro_precision"] == pytest.approx(5.0 / 6.0)
    assert metrics["macro_recall"] == pytest.approx(5.0 / 6.0)
    assert metrics["macro_f1"] == pytest.approx(7.0 / 9.0)
    assert metrics["mcc"] == pytest.approx(0.7, rel=1e-6)
