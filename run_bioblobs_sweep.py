"""W&B sweep entrypoint for baseline experiments."""

from __future__ import annotations

import argparse
from pathlib import Path

import wandb
from loguru import logger

from bioblobs.experiments import build_trial_output_dir, experiment_family_from_cfg
from bioblobs.training.baseline_runner import (
    apply_parameter_updates,
    build_run_name,
    compose_config,
    run_baseline_experiment,
    sanitize_path_component,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a single W&B sweep agent trial for baseline experiments.",
    )
    parser.add_argument(
        "--config-name",
        default="baseline_example",
        help="Hydra config name to compose before applying W&B sweep parameters.",
    )
    parser.add_argument(
        "--compose-override",
        action="append",
        default=[],
        dest="compose_overrides",
        help="Hydra override applied during config composition. Repeat as needed.",
    )
    args, _unknown = parser.parse_known_args()
    return args


def _sweep_parameters() -> dict[str, object]:
    return {
        str(key): value
        for key, value in dict(wandb.config).items()
        if not str(key).startswith("_")
    }


def main() -> None:
    """Run a single W&B sweep agent trial."""
    args = parse_args()
    wandb.init()
    sweep_parameters = _sweep_parameters()

    cfg = compose_config(args.config_name, overrides=args.compose_overrides)
    cfg = apply_parameter_updates(cfg, sweep_parameters)
    cfg.wandb.use_wandb = True
    family = experiment_family_from_cfg(cfg)
    cfg.wandb.job_name = "baseline_sweep" if family == "baselines" else "mil_tune"
    cfg.wandb.job_type = "sweep_train" if family == "baselines" else "mil_tune"

    wandb.run.name = f"{build_run_name(cfg)}_{wandb.run.id}"

    run_id = sanitize_path_component(getattr(wandb.run, "id", wandb.run.name))
    raw_sweep_id = getattr(wandb.run, "sweep_id", None)
    if raw_sweep_id is None:
        raw_sweep = getattr(wandb.run, "sweep", None)
        raw_sweep_id = getattr(raw_sweep, "id", None)
    sweep_id = sanitize_path_component(raw_sweep_id or "active")
    output_dir = build_trial_output_dir(
        Path("outputs"),
        cfg,
        sweep_id=sweep_id,
        run_id=run_id,
    )

    logger.info("Sweep parameters: {}", sweep_parameters)
    if args.compose_overrides:
        logger.info("Compose overrides: {}", args.compose_overrides)
    result = run_baseline_experiment(
        cfg,
        output_dir,
        wandb_experiment=wandb.run,
        save_last_checkpoint=False,
    )

    if hasattr(wandb.run, "summary"):
        wandb.run.summary["sweep_parameters"] = sweep_parameters
        wandb.run.summary["sweep_run_output_dir"] = result["output_dir"]

    wandb.finish()


if __name__ == "__main__":
    main()
