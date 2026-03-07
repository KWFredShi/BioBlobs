"""Tests for the shared baseline runner."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from bioblobs.training import baseline_runner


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
                "num_workers": 0,
                "epochs": 1,
                "use_cosine_schedule": False,
            },
            "wandb": {
                "use_wandb": False,
                "job_name": "unit_test",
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
    assert payload["best_val_acc"] == pytest.approx(0.82)
    assert payload["best_val_loss"] == pytest.approx(0.41)
    assert payload["test_acc"] == pytest.approx(0.77)
    assert payload["test_loss"] == pytest.approx(0.23)
