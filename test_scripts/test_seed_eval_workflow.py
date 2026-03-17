"""Tests for the sweep wrapper and fixed-seed evaluation workflow."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import run_baseline_seed_runs
import run_bioblobs_sweep
import run_mil_sweep
import run_prepare_esm2_cache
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
    assert aggregate["best_val_metric_name"] == "best_val_acc"
    assert aggregate["test_primary_metric_name"] == "test_acc"
    assert aggregate["best_val_metric_mean"] == pytest.approx(0.85)
    assert aggregate["test_primary_metric_mean"] == pytest.approx(0.75)
    assert aggregate["best_val_acc_mean"] == pytest.approx(0.85)
    assert aggregate["test_acc_mean"] == pytest.approx(0.75)
    assert aggregate["test_loss_std"] == pytest.approx(0.070710678, rel=1e-6)


def test_sweep_main_applies_dotted_parameters_and_disables_last_checkpoint(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    captured: dict[str, object] = {}
    fake_run = SimpleNamespace(id="abc123", name="sweep-run", summary={}, sweep_id="sweep123")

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
    monkeypatch.setattr(run_bioblobs_sweep, "build_trial_output_dir", lambda *args, **kwargs: tmp_path)

    def fake_run_baseline_experiment(cfg, output_dir, *, wandb_experiment=None, save_last_checkpoint=True):
        captured["cfg"] = cfg
        captured["output_dir"] = output_dir
        captured["wandb_experiment"] = wandb_experiment
        captured["save_last_checkpoint"] = save_last_checkpoint
        return {"output_dir": str(output_dir)}

    monkeypatch.setattr(run_bioblobs_sweep, "run_baseline_experiment", fake_run_baseline_experiment)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_bioblobs_sweep.py",
            "--compose-override",
            "encoders=gearnet",
            "--compose-override",
            "datasets.split=structure",
            "training.lr=9e-4",
        ],
    )

    run_bioblobs_sweep.main()

    cfg = captured["cfg"]
    assert cfg.encoders.name == "gearnet"
    assert cfg.datasets.split == "structure"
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


def test_mil_sweep_main_defaults_to_config_mil_and_uses_mil_job_metadata(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    captured: dict[str, object] = {}
    fake_run = SimpleNamespace(id="mil123", name="mil-run", summary={}, sweep_id="mil-sweep")

    monkeypatch.setattr(run_mil_sweep.wandb, "init", lambda: None)
    monkeypatch.setattr(run_mil_sweep.wandb, "finish", lambda: None)
    monkeypatch.setattr(run_mil_sweep.wandb, "config", {"training.lr": 5e-4})
    monkeypatch.setattr(run_mil_sweep.wandb, "run", fake_run)
    monkeypatch.setattr(run_mil_sweep, "build_trial_output_dir", lambda *args, **kwargs: tmp_path)

    def fake_compose_config(name, overrides=None):
        captured["config_name"] = name
        captured["compose_overrides"] = list(overrides or [])
        cfg = _base_cfg()
        cfg.partitioners = {
            "enabled": True,
            "name": "diffpool",
        }
        cfg.decoders = {
            "_target_": "bioblobs.modules.decoders.mil_decoder.MILDecoder",
            "dropout": 0.1,
        }
        return cfg

    def fake_run_baseline_experiment(cfg, output_dir, *, wandb_experiment=None, save_last_checkpoint=True):
        captured["cfg"] = cfg
        captured["output_dir"] = output_dir
        captured["wandb_experiment"] = wandb_experiment
        captured["save_last_checkpoint"] = save_last_checkpoint
        return {"output_dir": str(output_dir)}

    monkeypatch.setattr(run_mil_sweep, "compose_config", fake_compose_config)
    monkeypatch.setattr(run_mil_sweep, "run_baseline_experiment", fake_run_baseline_experiment)
    monkeypatch.setattr(sys, "argv", ["run_mil_sweep.py"])

    run_mil_sweep.main()

    assert captured["config_name"] == "config_mil"
    assert captured["cfg"].wandb.job_name == "mil_tune"
    assert captured["cfg"].wandb.job_type == "mil_tune"
    assert captured["cfg"].training.lr == pytest.approx(5e-4)
    assert captured["wandb_experiment"] is fake_run
    assert captured["save_last_checkpoint"] is False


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
            "best_val_metric_name": "val_acc",
            "best_val_metric": 0.8 + (0.05 * int(cfg.training.seed)),
            "best_val_loss": 0.3 - (0.01 * int(cfg.training.seed)),
            "test_acc": 0.7 + (0.05 * int(cfg.training.seed)),
            "test_primary_metric_name": "accuracy",
            "test_primary_metric": 0.7 + (0.05 * int(cfg.training.seed)),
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
        / "baselines"
        / "ec"
        / "random"
        / "gvp"
        / "seed_eval"
        / "best_of_entity__BioBlobs__sweep123"
        / "summary.json"
    )
    assert summary_path.exists()

    with summary_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    assert payload["fixed_seeds"] == [0, 1]
    assert payload["aggregate"]["test_primary_metric_mean"] == pytest.approx(0.725)
    assert payload["aggregate"]["test_acc_mean"] == pytest.approx(0.725)
    assert Path(payload["best_config_path"]).exists()


def test_seed_run_main_supports_encoder_configs_without_num_layers_or_drop_rate(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    esm2_cfg = OmegaConf.create(
        {
            "datasets": {
                "dataset_name": "ec",
                "split": "random",
            },
            "encoders": {
                "name": "esm2_static",
                "model_name": "facebook/esm2_t30_150M_UR50D",
                "repr_layer": -1,
                "cache_dir": "esm2_static_cache",
                "precompute_missing": False,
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
                "epochs": 40,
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
    best_run = SimpleNamespace(
        id="run-esm2",
        name="best-esm2",
        state="finished",
        updatedAt="2026-03-06T12:00:00+00:00",
        path=["entity", "BioBlobs", "run-esm2"],
        summary={"best_val_acc": 0.9, "best_val_loss": 0.2},
        config={"resolved_cfg": OmegaConf.to_container(esm2_cfg, resolve=True)},
    )
    fake_api = SimpleNamespace(
        sweep=lambda path: SimpleNamespace(runs=[best_run]),
    )

    monkeypatch.setattr(run_baseline_seed_runs.wandb, "Api", lambda: fake_api)
    monkeypatch.setattr(run_baseline_seed_runs.wandb, "finish", lambda: None)
    monkeypatch.setattr(run_baseline_seed_runs.wandb, "run", None)
    monkeypatch.setattr(
        run_baseline_seed_runs,
        "run_baseline_experiment",
        lambda cfg, output_dir: {
            "output_dir": str(output_dir),
            "best_checkpoint_path": str(Path(output_dir) / "best.ckpt"),
            "best_val_acc": 0.81,
            "best_val_metric_name": "val_acc",
            "best_val_metric": 0.81,
            "best_val_loss": 0.24,
            "test_acc": 0.75,
            "test_primary_metric_name": "accuracy",
            "test_primary_metric": 0.75,
            "test_loss": 0.19,
        },
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_baseline_seed_runs.py",
            "--sweep-id",
            "entity/BioBlobs/sweep-esm2",
            "--num-runs",
            "1",
        ],
    )

    run_baseline_seed_runs.main()

    summary_path = (
        tmp_path
        / "outputs"
        / "baselines"
        / "ec"
        / "random"
        / "esm2_static"
        / "seed_eval"
        / "best_of_entity__BioBlobs__sweep-esm2"
        / "summary.json"
    )
    assert summary_path.exists()

    with summary_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    assert payload["best_hyperparameters"]["encoders"]["name"] == "esm2_static"
    assert payload["best_hyperparameters"]["encoders"]["precompute_missing"] is False
    assert "num_layers" not in payload["best_hyperparameters"]["encoders"]


def test_seed_run_main_uses_task_aware_go_metrics(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    go_cfg = OmegaConf.create(
        {
            "datasets": {
                "dataset_name": "go",
                "go_branch": "molecular_function",
                "split": "random",
            },
            "encoders": {
                "name": "esm2_static",
                "model_name": "facebook/esm2_t30_150M_UR50D",
            },
            "partitioners": {"enabled": False},
            "decoders": {"drop_rate": 0.1},
            "training": {
                "seed": 42,
                "batch_size": 64,
                "lr": 1e-3,
                "weight_decay": 0.0,
                "warmup_epochs": 5,
                "epochs": 40,
                "use_cosine_schedule": True,
            },
            "tasks": {
                "monitor_metric": "val_fmax",
                "monitor_mode": "max",
                "primary_metric": "fmax",
            },
            "wandb": {
                "project_name": "BioBlobs",
                "use_wandb": False,
                "job_name": "baseline",
                "tags": [],
            },
        }
    )
    lower_run = SimpleNamespace(
        id="run-go-low",
        name="go-low",
        state="finished",
        updatedAt="2026-03-06T12:00:00+00:00",
        path=["entity", "BioBlobs", "run-go-low"],
        summary={"best_val_fmax": 0.54, "best_val_loss": 0.22},
        config={"resolved_cfg": OmegaConf.to_container(go_cfg, resolve=True)},
    )
    higher_run = SimpleNamespace(
        id="run-go-high",
        name="go-high",
        state="finished",
        updatedAt="2026-03-06T13:00:00+00:00",
        path=["entity", "BioBlobs", "run-go-high"],
        summary={"best_val_fmax": 0.61, "best_val_loss": 0.28},
        config={"resolved_cfg": OmegaConf.to_container(go_cfg, resolve=True)},
    )
    fake_api = SimpleNamespace(
        sweep=lambda path: SimpleNamespace(runs=[lower_run, higher_run]),
    )

    monkeypatch.setattr(run_baseline_seed_runs.wandb, "Api", lambda: fake_api)
    monkeypatch.setattr(run_baseline_seed_runs.wandb, "finish", lambda: None)
    monkeypatch.setattr(run_baseline_seed_runs.wandb, "run", None)
    monkeypatch.setattr(
        run_baseline_seed_runs,
        "run_baseline_experiment",
        lambda cfg, output_dir: {
            "output_dir": str(output_dir),
            "best_checkpoint_path": str(Path(output_dir) / "best.ckpt"),
            "best_val_fmax": 0.6,
            "best_val_metric_name": "val_fmax",
            "best_val_metric": 0.6,
            "best_val_loss": 0.25,
            "test_fmax": 0.58,
            "test_primary_metric_name": "fmax",
            "test_primary_metric": 0.58,
            "test_loss": 0.19,
        },
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_baseline_seed_runs.py",
            "--sweep-id",
            "entity/BioBlobs/sweep-go",
            "--num-runs",
            "1",
        ],
    )

    run_baseline_seed_runs.main()

    summary_path = (
        tmp_path
        / "outputs"
        / "baselines"
        / "go_molecular_function"
        / "random"
        / "esm2_static"
        / "seed_eval"
        / "best_of_entity__BioBlobs__sweep-go"
        / "summary.json"
    )
    with summary_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    assert payload["selected_best_run_id"] == "run-go-high"
    assert payload["aggregate"]["test_primary_metric_name"] == "test_fmax"
    assert payload["aggregate"]["test_primary_metric_mean"] == pytest.approx(0.58)


def test_prepare_esm2_cache_main_composes_overrides_and_disables_wandb(
    monkeypatch: pytest.MonkeyPatch,
):
    captured: dict[str, object] = {}

    def fake_compose_config(name, overrides=None):
        captured["config_name"] = name
        captured["compose_overrides"] = list(overrides or [])
        return _base_cfg()

    def fake_get_dataset(cfg):
        captured["cfg"] = cfg
        return ([1], [2], [3], 7)

    monkeypatch.setattr(run_prepare_esm2_cache, "compose_config", fake_compose_config)
    monkeypatch.setattr(run_prepare_esm2_cache, "get_dataset", fake_get_dataset)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_prepare_esm2_cache.py",
            "--compose-override",
            "encoders=esm2_static",
            "--compose-override",
            "datasets.split=structure",
        ],
    )

    run_prepare_esm2_cache.main()

    assert captured["config_name"] == "baseline_example"
    assert captured["compose_overrides"] == ["encoders=esm2_static", "datasets.split=structure"]
    cfg = captured["cfg"]
    assert cfg.wandb.use_wandb is False


@pytest.mark.parametrize(
    ("filename", "expected_encoder", "expected_split"),
    [
        ("baseline_gvp_ec_random.yaml", "gvp", "random"),
        ("baseline_gvp_ec_structure.yaml", "gvp", "structure"),
        ("baseline_gearnet_ec_random.yaml", "gearnet", "random"),
        ("baseline_gearnet_ec_structure.yaml", "gearnet", "structure"),
        ("baseline_gearnet_edge_ec_random.yaml", "gearnet_edge", "random"),
        ("baseline_gearnet_edge_ec_structure.yaml", "gearnet_edge", "structure"),
        ("baseline_esm2_static_ec_random.yaml", "esm2_static", "random"),
        ("baseline_esm2_static_ec_structure.yaml", "esm2_static", "structure"),
    ],
)
def test_baseline_sweep_presets_use_valid_encoder_specific_keys(
    filename: str,
    expected_encoder: str,
    expected_split: str,
):
    preset_path = REPO_ROOT / "conf" / "sweeps" / filename
    with preset_path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)

    command = payload["command"]
    parameters = payload["parameters"]

    assert "--config-name" in command
    assert "baseline_example" in command
    assert f"encoders={expected_encoder}" in command
    assert f"datasets.split={expected_split}" in command

    has_encoder_depth = "encoders.num_layers" in parameters
    has_encoder_dropout = "encoders.drop_rate" in parameters
    has_precompute_flag = "encoders.precompute_missing" in parameters

    if expected_encoder == "esm2_static":
        assert not has_encoder_depth
        assert not has_encoder_dropout
        assert has_precompute_flag
        assert parameters["encoders.precompute_missing"]["value"] is False
    else:
        assert has_encoder_depth
        assert has_encoder_dropout
        assert not has_precompute_flag
