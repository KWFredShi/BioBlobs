"""Run fixed-seed baseline evaluations from the best W&B sweep config."""

from __future__ import annotations

import argparse
from pathlib import Path

import wandb
from loguru import logger
from omegaconf import ListConfig, OmegaConf

from bioblobs.training.baseline_runner import (
    clone_config,
    derive_experiment_id,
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
    resolve_best_sweep_run,
    resolved_config_from_run,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run 1-3 fixed-seed baseline evaluations from the best sweep config.",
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
    best_run = resolve_best_sweep_run(api, args.sweep_id)
    resolved_cfg = OmegaConf.create(resolved_config_from_run(best_run))
    resolved_cfg = merge_dotlist_overrides(resolved_cfg, args.overrides)

    experiment_id = derive_experiment_id(resolved_cfg)
    export_dir = build_best_config_export_dir(
        Path("outputs") / "best_configs",
        experiment_id,
        args.sweep_id,
    )
    export_paths = export_best_run_bundle(best_run, export_dir)

    base_cfg = OmegaConf.load(export_paths["best_config_path"])
    base_cfg = merge_dotlist_overrides(base_cfg, args.overrides)
    base_cfg.wandb.use_wandb = True
    base_cfg.wandb.job_type = "seed_eval"
    base_cfg.wandb.group = build_seed_group(base_cfg, args.sweep_id)
    base_cfg.wandb.tags = _merge_seed_tags(base_cfg.wandb.get("tags"), args.sweep_id)
    base_cfg.wandb.job_name = f"seed_eval_{experiment_id}"

    output_dir = seed_eval_output_dir(Path("outputs") / "seed_runs", experiment_id, args.sweep_id)
    per_seed_results: list[dict[str, object]] = []

    logger.info("Selected best run: {}", getattr(best_run, "name", getattr(best_run, "id", "unknown")))
    logger.info("Running fixed seeds: {}", seeds)

    for seed in seeds:
        seed_cfg = clone_config(base_cfg, resolve=False)
        seed_cfg.training.seed = seed
        seed_cfg.wandb.job_name = f"seed_eval_{experiment_id}_seed{seed}"

        seed_output_dir = output_dir / f"seed_{seed}"
        result = run_baseline_experiment(seed_cfg, seed_output_dir)
        result["seed"] = seed
        per_seed_results.append(result)

        if wandb.run is not None:
            wandb.finish()

    aggregate = aggregate_seed_metrics(per_seed_results)
    summary_payload = {
        "source_sweep_id": args.sweep_id,
        "selected_best_run_id": getattr(best_run, "id", None),
        "selected_best_run_name": getattr(best_run, "name", None),
        "best_config_path": export_paths["best_config_path"],
        "best_run_metadata_path": export_paths["best_run_metadata_path"],
        "fixed_seeds": seeds,
        "best_hyperparameters": {
            "training": {
                "lr": base_cfg.training.lr,
                "batch_size": base_cfg.training.batch_size,
                "weight_decay": base_cfg.training.weight_decay,
                "warmup_epochs": base_cfg.training.warmup_epochs,
                "epochs": base_cfg.training.epochs,
                "use_cosine_schedule": base_cfg.training.use_cosine_schedule,
            },
            "encoders": {
                "name": base_cfg.encoders.name,
                "num_layers": base_cfg.encoders.num_layers,
                "drop_rate": base_cfg.encoders.drop_rate,
            },
            "decoders": {
                "drop_rate": base_cfg.decoders.drop_rate,
            },
        },
        "aggregate": aggregate,
        "per_seed_results": [
            {
                "seed": result["seed"],
                "output_dir": result["output_dir"],
                "best_checkpoint_path": result["best_checkpoint_path"],
                "best_val_acc": result["best_val_acc"],
                "best_val_loss": result["best_val_loss"],
                "test_acc": result["test_acc"],
                "test_loss": result["test_loss"],
            }
            for result in per_seed_results
        ],
    }

    write_seed_summary_json(output_dir, summary_payload)
    write_seed_summary_csv(output_dir, per_seed_results, aggregate)
    logger.info(
        "Seed evaluation complete. Test acc mean {:.4f} +/- {:.4f}",
        aggregate["test_acc_mean"],
        aggregate["test_acc_std"],
    )


if __name__ == "__main__":
    main()
