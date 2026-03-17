"""Tests for structured experiment naming and output layout."""

from __future__ import annotations

import sys
from pathlib import Path

from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from bioblobs.experiments import (
    build_seed_eval_output_dir,
    build_single_run_output_dir,
    build_trial_output_dir,
    dataset_slug_from_cfg,
    derive_experiment_id,
)


def _baseline_cfg():
    return OmegaConf.create(
        {
            "datasets": {
                "dataset_name": "go",
                "go_branch": "biological_process",
                "split": "structure",
            },
            "encoders": {"name": "esm2_static"},
            "partitioners": {"enabled": False},
            "wandb": {"job_name": "baseline_probe"},
            "tasks": {
                "monitor_metric": "val_fmax",
                "primary_metric": "fmax",
            },
        }
    )


def _mil_cfg():
    return OmegaConf.create(
        {
            "datasets": {
                "dataset_name": "pfam",
                "split": "random",
            },
            "encoders": {"name": "esm2_static"},
            "partitioners": {
                "enabled": True,
                "name": "bioblobs",
            },
            "wandb": {"job_name": "mil_probe"},
            "tasks": {
                "monitor_metric": "val_acc",
                "primary_metric": "accuracy",
            },
        }
    )


def test_dataset_slug_examples():
    assert dataset_slug_from_cfg(_baseline_cfg()) == "go_biological_process"
    assert dataset_slug_from_cfg(_mil_cfg()) == "pfam"


def test_baseline_and_mil_layouts_do_not_collide():
    baseline_cfg = _baseline_cfg()
    mil_cfg = _mil_cfg()

    baseline_single = build_single_run_output_dir(
        "outputs",
        baseline_cfg,
        timestamp="2026-03-17_10-00-00",
    )
    mil_single = build_single_run_output_dir(
        "outputs",
        mil_cfg,
        timestamp="2026-03-17_10-00-00",
    )

    assert baseline_single != mil_single
    assert "go_biological_process" in str(baseline_single)
    assert "bioblobs" in str(mil_single)

    baseline_trial = build_trial_output_dir(
        "outputs",
        baseline_cfg,
        sweep_id="entity/project/sweep-go",
        run_id="run123",
    )
    mil_trial = build_trial_output_dir(
        "outputs",
        mil_cfg,
        sweep_id="entity/project/sweep-mil",
        run_id="run456",
    )
    assert baseline_trial != mil_trial
    assert baseline_trial.parts[-4:] == (
        "sweep",
        "entity__project__sweep-go",
        "trials",
        "run123",
    )
    assert mil_trial.parts[-4:] == (
        "tune",
        "entity__project__sweep-mil",
        "trials",
        "run456",
    )

    baseline_seed_dir = build_seed_eval_output_dir(
        "outputs",
        baseline_cfg,
        sweep_id="entity/project/sweep-go",
    )
    mil_seed_dir = build_seed_eval_output_dir(
        "outputs",
        mil_cfg,
        sweep_id="entity/project/sweep-mil",
    )
    assert baseline_seed_dir != mil_seed_dir
    assert derive_experiment_id(baseline_cfg) == "go_biological_process_structure_esm2_static"
    assert derive_experiment_id(mil_cfg) == "pfam_random_esm2_static_bioblobs_mil"
