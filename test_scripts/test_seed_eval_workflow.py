"""Tests for the sweep wrapper and fixed-seed evaluation workflow."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import run_baseline_seed_runs
import run_bioblobs_sweep
from bioblobs.training.seed_eval import aggregate_seed_metrics, fixed_seed_list


def _base_cfg():
    return OmegaConf.create(
        {
            "datasets": {
                "dataset_name": "ec",
                "split": "random",
            },
            "encoders": {
                "name": "gvp",
                "num_layers": 3,
                "drop_rate": 0.1,
            },
            "decoders": {
                "drop_rate": 0.1,
            },
            "training": {
                "seed": 42,
                "batch_size": 64,
                "lr": 1e-3,
                "weight_decay": 0.0,
                "warmup_epochs": 5,
                "epochs": 100,
                "use_cosine_schedule": True,
            },
            "wandb": {
                "project_name": "BioBlobs",
                "use_wandb": False,
                "job_name": "baseline",
                "tags": [],
            },
        }
    )


def test_fixed_seed_list_and_aggregate_metrics():
    assert fixed_seed_list(1) == [0]
    assert fixed_seed_list(2) == [0, 1]
    assert fixed_seed_list(3) == [0, 1, 2]
    with pytest.raises(ValueError, match="num_runs must be one of 1, 2, or 3"):
        fixed_seed_list(4)

    aggregate = aggregate_seed_metrics(
        [
            {"best_val_acc": 0.8, "test_acc": 0.7, "test_loss": 0.3},
            {"best_val_acc": 0.9, "test_acc": 0.8, "test_loss": 0.2},
        ]
    )
    assert aggregate["best_val_acc_mean"] == pytest.approx(0.85)
    assert aggregate["test_acc_mean"] == pytest.approx(0.75)
    assert aggregate["test_loss_std"] == pytest.approx(0.070710678, rel=1e-6)


def test_sweep_main_applies_dotted_parameters_and_disables_last_checkpoint(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    captured: dict[str, object] = {}
    fake_run = SimpleNamespace(id="abc123", name="sweep-run", summary={})

    monkeypatch.setattr(run_bioblobs_sweep.wandb, "init", lambda: None)
    monkeypatch.setattr(run_bioblobs_sweep.wandb, "finish", lambda: None)
    monkeypatch.setattr(run_bioblobs_sweep.wandb, "config", {
        "training.lr": 3e-4,
        "training.batch_size": 128,
        "training.weight_decay": 1e-4,
        "training.warmup_epochs": 0,
        "training.epochs": 40,
        "training.use_cosine_schedule": True,
        "encoders.drop_rate": 0.2,
        "decoders.drop_rate": 0.1,
        "encoders.num_layers": 4,
    })
    monkeypatch.setattr(run_bioblobs_sweep.wandb, "run", fake_run)
    monkeypatch.setattr(run_bioblobs_sweep, "compose_config", lambda name: _base_cfg())
    monkeypatch.setattr(run_bioblobs_sweep, "ensure_output_dir", lambda path: tmp_path)

    def fake_run_baseline_experiment(cfg, output_dir, *, wandb_experiment=None, save_last_checkpoint=True):
        captured["cfg"] = cfg
        captured["output_dir"] = output_dir
        captured["wandb_experiment"] = wandb_experiment
        captured["save_last_checkpoint"] = save_last_checkpoint
        return {"output_dir": str(output_dir)}

    monkeypatch.setattr(run_bioblobs_sweep, "run_baseline_experiment", fake_run_baseline_experiment)

    run_bioblobs_sweep.main()

    cfg = captured["cfg"]
    assert cfg.training.lr == pytest.approx(3e-4)
    assert cfg.training.batch_size == 128
    assert cfg.training.weight_decay == pytest.approx(1e-4)
    assert cfg.training.warmup_epochs == 0
    assert cfg.training.epochs == 40
    assert cfg.encoders.drop_rate == pytest.approx(0.2)
    assert cfg.encoders.num_layers == 4
    assert cfg.decoders.drop_rate == pytest.approx(0.1)
    assert cfg.wandb.use_wandb is True
    assert captured["wandb_experiment"] is fake_run
    assert captured["save_last_checkpoint"] is False
    assert fake_run.summary["sweep_run_output_dir"] == str(tmp_path)


def test_seed_run_main_uses_fixed_seeds_and_writes_summaries(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    best_run = SimpleNamespace(
        id="run-best",
        name="best-run",
        state="finished",
        updatedAt="2026-03-06T12:00:00+00:00",
        path=["entity", "BioBlobs", "run-best"],
        summary={"best_val_acc": 0.9, "best_val_loss": 0.2},
        config={"resolved_cfg": OmegaConf.to_container(_base_cfg(), resolve=True)},
    )
    fake_api = SimpleNamespace(
        sweep=lambda path: SimpleNamespace(runs=[best_run]),
    )
    executed_seeds: list[int] = []

    monkeypatch.setattr(run_baseline_seed_runs.wandb, "Api", lambda: fake_api)
    monkeypatch.setattr(run_baseline_seed_runs.wandb, "finish", lambda: None)
    monkeypatch.setattr(run_baseline_seed_runs.wandb, "run", None)

    def fake_run_baseline_experiment(cfg, output_dir):
        executed_seeds.append(int(cfg.training.seed))
        return {
            "output_dir": str(output_dir),
            "best_checkpoint_path": str(Path(output_dir) / "best.ckpt"),
            "best_val_acc": 0.8 + (0.05 * int(cfg.training.seed)),
            "best_val_loss": 0.3 - (0.01 * int(cfg.training.seed)),
            "test_acc": 0.7 + (0.05 * int(cfg.training.seed)),
            "test_loss": 0.2 - (0.01 * int(cfg.training.seed)),
        }

    monkeypatch.setattr(run_baseline_seed_runs, "run_baseline_experiment", fake_run_baseline_experiment)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_baseline_seed_runs.py",
            "--sweep-id",
            "entity/BioBlobs/sweep123",
            "--num-runs",
            "2",
        ],
    )

    run_baseline_seed_runs.main()

    assert executed_seeds == [0, 1]

    summary_path = (
        tmp_path
        / "outputs"
        / "seed_runs"
        / "ec_random_gvp"
        / "entity__BioBlobs__sweep123"
        / "summary.json"
    )
    assert summary_path.exists()

    with summary_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    assert payload["fixed_seeds"] == [0, 1]
    assert payload["aggregate"]["test_acc_mean"] == pytest.approx(0.725)
    assert Path(payload["best_config_path"]).exists()
