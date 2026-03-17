"""Run fixed-seed experiment evaluations from the best W&B sweep config."""

from __future__ import annotations

import argparse
from pathlib import Path

import wandb
from loguru import logger
from omegaconf import DictConfig, ListConfig, OmegaConf

from bioblobs.experiments import (
    monitor_mode_from_cfg,
    monitor_summary_key_from_cfg,
    test_primary_metric_key_from_cfg,
)
from bioblobs.training.baseline_runner import (
    clone_config,
    merge_dotlist_overrides,
    run_baseline_experiment,
)
from bioblobs.training.seed_eval import (
    aggregate_seed_metrics,
    build_seed_group,
    fixed_seed_list,
    seed_eval_output_dir,
    write_seed_summary_csv,
    write_seed_summary_json,
)
from bioblobs.training.sweep_utils import (
    build_best_config_export_dir,
    export_best_run_bundle,
    resolved_config_from_run,
    select_best_sweep_run,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run 1-3 fixed-seed experiment evaluations from the best sweep config.",
    )
    parser.add_argument(
        "--sweep-id",
        required=True,
        help="W&B sweep path, typically in the form entity/project/sweep_id.",
    )
    parser.add_argument(
        "--num-runs",
        type=int,
        choices=[1, 2, 3],
        required=True,
        help="Number of fixed seeds to evaluate. Uses seeds 0, 1, 2 in order.",
    )
    parser.add_argument(
        "overrides",
        nargs="*",
        help="Optional OmegaConf dotlist overrides applied after loading best_config.yaml.",
    )
    return parser.parse_args()


def _resolved_section(cfg: DictConfig, section_name: str) -> dict[str, object]:
    section = cfg.get(section_name)
    if section is None:
        return {}
    return OmegaConf.to_container(section, resolve=True)  # type: ignore[return-value]


def _merge_seed_tags(existing_tags: object, sweep_id: str) -> list[str]:
    tags = []
    if isinstance(existing_tags, (list, ListConfig)):
        tags.extend(str(tag) for tag in existing_tags)
    elif existing_tags:
        tags.append(str(existing_tags))

    for tag in ("seed_eval", f"source_sweep:{sweep_id}"):
        if tag not in tags:
            tags.append(tag)
    return tags


def main() -> None:
    args = parse_args()
    seeds = fixed_seed_list(args.num_runs)

    api = wandb.Api()
    sweep = api.sweep(args.sweep_id)
    runs = list(getattr(sweep, "runs", []))
    if not runs:
        raise ValueError(f"Sweep {args.sweep_id!r} has no runs.")

    reference_run = next(
        (run for run in runs if resolved_config_from_run(run)),
        None,
    )
    if reference_run is None:
        raise ValueError("No sweep runs contained a resolved config payload.")

    reference_cfg = OmegaConf.create(resolved_config_from_run(reference_run))
    best_metric_key = monitor_summary_key_from_cfg(reference_cfg)
    best_run = select_best_sweep_run(
        runs,
        primary_metric=best_metric_key,
        secondary_metric="best_val_loss",
        primary_mode=monitor_mode_from_cfg(reference_cfg),
    )
    resolved_cfg = OmegaConf.create(resolved_config_from_run(best_run))
    resolved_cfg = merge_dotlist_overrides(resolved_cfg, args.overrides)

    export_dir = build_best_config_export_dir(
        Path("outputs"),
        resolved_cfg,
        args.sweep_id,
    )
    export_paths = export_best_run_bundle(best_run, export_dir)

    base_cfg = OmegaConf.load(export_paths["best_config_path"])
    base_cfg = merge_dotlist_overrides(base_cfg, args.overrides)
    base_cfg.wandb.use_wandb = True
    base_cfg.wandb.job_type = "seed_eval"
    base_cfg.wandb.group = build_seed_group(base_cfg, args.sweep_id)
    base_cfg.wandb.tags = _merge_seed_tags(base_cfg.wandb.get("tags"), args.sweep_id)
    base_cfg.wandb.job_name = "seed_eval"

    best_metric_key = monitor_summary_key_from_cfg(base_cfg)
    test_metric_key = test_primary_metric_key_from_cfg(base_cfg)
    output_dir = seed_eval_output_dir(Path("outputs"), base_cfg, args.sweep_id)
    per_seed_results: list[dict[str, object]] = []

    logger.info("Selected best run: {}", getattr(best_run, "name", getattr(best_run, "id", "unknown")))
    logger.info("Running fixed seeds: {}", seeds)

    for seed in seeds:
        seed_cfg = clone_config(base_cfg, resolve=False)
        seed_cfg.training.seed = seed
        seed_cfg.wandb.job_name = f"seed_eval_seed{seed}"

        seed_output_dir = output_dir / f"seed_{seed}"
        result = run_baseline_experiment(seed_cfg, seed_output_dir)
        result["seed"] = seed
        per_seed_results.append(result)

        if wandb.run is not None:
            wandb.finish()

    aggregate = aggregate_seed_metrics(
        per_seed_results,
        best_metric_key=best_metric_key,
        test_metric_key=test_metric_key,
    )
    summary_payload = {
        "source_sweep_id": args.sweep_id,
        "selected_best_run_id": getattr(best_run, "id", None),
        "selected_best_run_name": getattr(best_run, "name", None),
        "best_config_path": export_paths["best_config_path"],
        "best_run_metadata_path": export_paths["best_run_metadata_path"],
        "fixed_seeds": seeds,
        "best_hyperparameters": {
            "training": _resolved_section(base_cfg, "training"),
            "encoders": _resolved_section(base_cfg, "encoders"),
            "partitioners": _resolved_section(base_cfg, "partitioners"),
            "decoders": _resolved_section(base_cfg, "decoders"),
        },
        "aggregate": aggregate,
        "per_seed_results": [
            {
                "seed": result["seed"],
                "output_dir": result["output_dir"],
                "best_checkpoint_path": result["best_checkpoint_path"],
                "best_val_metric_name": result["best_val_metric_name"],
                "best_val_metric": result["best_val_metric"],
                "best_val_loss": result["best_val_loss"],
                "test_primary_metric_name": result["test_primary_metric_name"],
                "test_primary_metric": result["test_primary_metric"],
                "test_loss": result["test_loss"],
            }
            for result in per_seed_results
        ],
    }

    write_seed_summary_json(output_dir, summary_payload)
    write_seed_summary_csv(output_dir, per_seed_results, aggregate)
    logger.info(
        "Seed evaluation complete. {} mean {:.4f} +/- {:.4f}",
        aggregate["test_primary_metric_name"],
        aggregate["test_primary_metric_mean"],
        aggregate["test_primary_metric_std"],
    )


if __name__ == "__main__":
    main()
