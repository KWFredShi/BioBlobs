"""Tests for the shared baseline runner."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from bioblobs.training import baseline_runner
import run_bioblobs_mil


def _minimal_cfg():
    return OmegaConf.create(
        {
            "datasets": {
                "dataset_name": "ec",
                "split": "random",
            },
            "encoders": {
                "name": "gvp",
            },
            "training": {
                "seed": 0,
                "batch_size": 2,
                "num_workers": 1,
                "epochs": 1,
                "use_cosine_schedule": False,
            },
            "wandb": {
                "use_wandb": False,
                "job_name": "unit_test",
            },
            "tasks": {
                "problem_type": "multi_class",
                "loss": "cross_entropy",
                "metrics": ["accuracy", "macro_precision", "macro_recall"],
                "monitor_metric": "val_acc",
                "monitor_mode": "max",
                "primary_metric": "accuracy",
            },
        }
    )


class _FakeLightningModule:
    def __init__(self, cfg, num_classes):
        self.cfg = cfg
        self.num_classes = num_classes
        self._params = [torch.nn.Parameter(torch.ones(2)), torch.nn.Parameter(torch.ones(1))]

    def parameters(self):
        return self._params


class _FakeTrainer:
    last_instance = None

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.fit_args = None
        self.test_args = None
        _FakeTrainer.last_instance = self

    def fit(self, model, train_loader, val_loader):
        self.fit_args = (model, train_loader, val_loader)
        for callback in self.kwargs["callbacks"]:
            if isinstance(callback, baseline_runner.BestMetricTracker):
                callback.best_val_metric = 0.82
                callback.best_val_metric_epoch = 3
                callback.best_val_acc = 0.82
                callback.best_val_acc_epoch = 3
                callback.best_val_loss = 0.41
                callback.best_val_loss_epoch = 2
            if hasattr(callback, "best_model_path"):
                callback.best_model_path = str(Path(self.kwargs["default_root_dir"]) / "best.ckpt")

    def test(self, dataloaders=None, ckpt_path=None, weights_only=None):
        self.test_args = {
            "dataloaders": dataloaders,
            "ckpt_path": ckpt_path,
            "weights_only": weights_only,
        }
        return [{"test_acc": 0.77, "test_loss": 0.23}]


def test_run_baseline_experiment_uses_best_checkpoint_and_writes_summaries(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    cfg = _minimal_cfg()

    monkeypatch.setattr(baseline_runner, "set_seed", lambda seed: None)
    monkeypatch.setattr(
        baseline_runner,
        "get_dataset",
        lambda cfg: ([1, 2], [3], [4], 7),
    )
    monkeypatch.setattr(
        baseline_runner,
        "create_dataloader",
        lambda dataset, batch_size, num_workers, shuffle: {
            "dataset": list(dataset),
            "batch_size": batch_size,
            "num_workers": num_workers,
            "shuffle": shuffle,
        },
    )
    monkeypatch.setattr(baseline_runner, "BioBlobsLightningModule", _FakeLightningModule)
    monkeypatch.setattr(baseline_runner.pl, "Trainer", _FakeTrainer)

    result = baseline_runner.run_baseline_experiment(cfg, tmp_path)

    trainer = _FakeTrainer.last_instance
    assert trainer is not None
    assert trainer.test_args["ckpt_path"] == str(tmp_path / "best.ckpt")
    assert trainer.test_args["weights_only"] is False

    resolved_config_path = tmp_path / "resolved_config.yaml"
    assert resolved_config_path.exists()
    assert result["resolved_config_path"] == str(resolved_config_path)

    metrics_summary_path = tmp_path / "metrics_summary.json"
    assert metrics_summary_path.exists()
    with metrics_summary_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    assert payload["best_checkpoint_path"] == str(tmp_path / "best.ckpt")
    assert payload["best_val_metric_name"] == "val_acc"
    assert payload["best_val_metric"] == pytest.approx(0.82)
    assert payload["best_val_acc"] == pytest.approx(0.82)
    assert payload["best_val_loss"] == pytest.approx(0.41)
    assert payload["test_primary_metric_name"] == "accuracy"
    assert payload["test_primary_metric"] == pytest.approx(0.77)
    assert payload["test_acc"] == pytest.approx(0.77)
    assert payload["test_loss"] == pytest.approx(0.23)


def test_run_baseline_experiment_uses_task_monitor_for_multilabel_go(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    cfg = _minimal_cfg()
    cfg.datasets.dataset_name = "go"
    cfg.datasets.go_branch = "molecular_function"
    cfg.tasks.problem_type = "multi_label"
    cfg.tasks.loss = "bce_with_logits"
    cfg.tasks.metrics = ["fmax", "precision_at_fmax", "recall_at_fmax"]
    cfg.tasks.monitor_metric = "val_fmax"
    cfg.tasks.primary_metric = "fmax"

    class _GoTrainer(_FakeTrainer):
        def fit(self, model, train_loader, val_loader):
            self.fit_args = (model, train_loader, val_loader)
            for callback in self.kwargs["callbacks"]:
                if isinstance(callback, baseline_runner.BestMetricTracker):
                    callback.best_val_metric = 0.61
                    callback.best_val_metric_epoch = 4
                    callback.best_val_loss = 0.31
                    callback.best_val_loss_epoch = 2
                if hasattr(callback, "best_model_path"):
                    callback.best_model_path = str(Path(self.kwargs["default_root_dir"]) / "best.ckpt")

        def test(self, dataloaders=None, ckpt_path=None, weights_only=None):
            self.test_args = {
                "dataloaders": dataloaders,
                "ckpt_path": ckpt_path,
                "weights_only": weights_only,
            }
            return [
                {
                    "test_fmax": 0.59,
                    "test_precision_at_fmax": 0.63,
                    "test_recall_at_fmax": 0.56,
                    "test_bce_loss": 0.21,
                    "test_loss": 0.24,
                }
            ]

    monkeypatch.setattr(baseline_runner, "set_seed", lambda seed: None)
    monkeypatch.setattr(
        baseline_runner,
        "get_dataset",
        lambda cfg: ([1, 2], [3], [4], 7),
    )
    monkeypatch.setattr(
        baseline_runner,
        "create_dataloader",
        lambda dataset, batch_size, num_workers, shuffle: {
            "dataset": list(dataset),
            "batch_size": batch_size,
            "num_workers": num_workers,
            "shuffle": shuffle,
        },
    )
    monkeypatch.setattr(baseline_runner, "BioBlobsLightningModule", _FakeLightningModule)
    monkeypatch.setattr(baseline_runner.pl, "Trainer", _GoTrainer)

    result = baseline_runner.run_baseline_experiment(cfg, tmp_path)

    trainer = _GoTrainer.last_instance
    assert trainer is not None
    checkpoint_callback = next(
        callback
        for callback in trainer.kwargs["callbacks"]
        if hasattr(callback, "monitor")
    )
    assert checkpoint_callback.monitor == "val_fmax"

    assert result["best_val_metric_name"] == "val_fmax"
    assert result["best_val_metric"] == pytest.approx(0.61)
    assert result["best_val_fmax"] == pytest.approx(0.61)
    assert result["best_val_acc"] is None
    assert result["test_primary_metric_name"] == "fmax"
    assert result["test_primary_metric"] == pytest.approx(0.59)
    assert result["test_fmax"] == pytest.approx(0.59)
    assert result["test_precision_at_fmax"] == pytest.approx(0.63)
    assert result["test_recall_at_fmax"] == pytest.approx(0.56)


def test_run_bioblobs_mil_delegates_to_shared_runner(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    cfg = _minimal_cfg()
    cfg.partitioners = {"enabled": True}
    cfg.decoders = {"_target_": "bioblobs.modules.decoders.mil_decoder.MILDecoder"}

    captured = {}

    monkeypatch.setattr(
        run_bioblobs_mil,
        "run_baseline_experiment",
        lambda passed_cfg, output_dir: captured.update(
            {"cfg": passed_cfg, "output_dir": output_dir}
        ),
    )
    monkeypatch.setattr(
        run_bioblobs_mil,
        "build_single_run_output_dir",
        lambda base_dir, passed_cfg: tmp_path,
    )

    run_bioblobs_mil.main.__wrapped__(cfg)

    assert captured["cfg"] is cfg
    assert captured["output_dir"] == tmp_path
