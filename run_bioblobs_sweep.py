"""W&B sweep entrypoint for baseline experiments."""

from __future__ import annotations

from pathlib import Path

import wandb
from loguru import logger

from bioblobs.training.baseline_runner import (
    apply_parameter_updates,
    compose_config,
    derive_experiment_id,
    ensure_output_dir,
    run_baseline_experiment,
    sanitize_path_component,
)


def _sweep_parameters() -> dict[str, object]:
    return {
        str(key): value
        for key, value in dict(wandb.config).items()
        if not str(key).startswith("_")
    }


def main() -> None:
    """Run a single W&B sweep agent trial."""
    wandb.init()
    sweep_parameters = _sweep_parameters()

    cfg = compose_config("baseline_example")
    cfg = apply_parameter_updates(cfg, sweep_parameters)
    cfg.wandb.use_wandb = True
    cfg.wandb.job_name = "baseline_sweep"
    cfg.wandb.job_type = "sweep_train"

    run_id = sanitize_path_component(getattr(wandb.run, "id", wandb.run.name))
    experiment_id = derive_experiment_id(cfg)
    output_dir = ensure_output_dir(Path("outputs") / "sweeps" / experiment_id / run_id)

    logger.info("Sweep parameters: {}", sweep_parameters)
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
