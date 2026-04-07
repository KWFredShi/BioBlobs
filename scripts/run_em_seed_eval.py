"""Run fixed-seed evaluations from a resolved config file with optional overrides.

Unlike run_baseline_seed_runs.py (which fetches config from a W&B sweep),
this script takes a local config file directly. Useful for running experiments
with modified partitioner settings without creating a new sweep.

Supports parallel execution across GPUs:

    # Launch 3 seeds in parallel on different GPUs
    CUDA_VISIBLE_DEVICES=0 python scripts/run_em_seed_eval.py --seed 0 ... &
    CUDA_VISIBLE_DEVICES=1 python scripts/run_em_seed_eval.py --seed 1 ... &
    CUDA_VISIBLE_DEVICES=2 python scripts/run_em_seed_eval.py --seed 2 ... &
    wait

    # Aggregate results
    python scripts/run_em_seed_eval.py --aggregate-only --num-runs 3 ...

Or run all seeds sequentially (original behavior):

    python scripts/run_em_seed_eval.py --num-runs 3 ...
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from loguru import logger
from omegaconf import OmegaConf

from bioblobs.training.baseline_runner import (
    clone_config,
    ensure_output_dir,
    merge_dotlist_overrides,
    run_baseline_experiment,
)
from bioblobs.training.seed_eval import (
    aggregate_seed_metrics,
    fixed_seed_list,
    write_seed_summary_csv,
    write_seed_summary_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run 1-3 fixed-seed evaluations from a resolved config file.",
    )
    parser.add_argument(
        "--base-config",
        required=True,
        help="Path to a resolved_config.yaml (e.g., from a previous seed_eval run).",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory to write seed_0/, seed_1/, seed_2/, summary.json, summary.csv.",
    )
    parser.add_argument(
        "--num-runs",
        type=int,
        choices=[1, 2, 3],
        default=3,
        help="Number of fixed seeds to evaluate (default: 3).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        choices=[0, 1, 2],
        default=None,
        help="Run a single seed only (for parallel execution across GPUs).",
    )
    parser.add_argument(
        "--aggregate-only",
        action="store_true",
        help="Skip training; just read seed_*/metrics_summary.json and write summary.",
    )
    parser.add_argument(
        "overrides",
        nargs="*",
        help="OmegaConf dotlist overrides (e.g., partitioners.membership_entropy_weight=1e-3).",
    )
    return parser.parse_args()


def _load_config(args: argparse.Namespace) -> OmegaConf:
    base_cfg = OmegaConf.load(args.base_config)
    base_cfg = merge_dotlist_overrides(base_cfg, args.overrides)
    base_cfg.wandb.use_wandb = False
    return base_cfg


def _metric_keys(base_cfg):
    best_metric_key = f"best_{base_cfg.tasks.get('monitor_metric', 'val_acc')}"
    test_metric_key = f"test_{base_cfg.tasks.get('primary_metric', 'accuracy')}"
    if test_metric_key == "test_accuracy":
        test_metric_key = "test_acc"
    return best_metric_key, test_metric_key


def run_single_seed(args: argparse.Namespace) -> None:
    """Train a single seed and save its results."""
    base_cfg = _load_config(args)
    output_dir = ensure_output_dir(args.output_dir)
    seed = args.seed

    seed_cfg = clone_config(base_cfg, resolve=False)
    seed_cfg.training.seed = seed
    seed_output_dir = output_dir / f"seed_{seed}"

    logger.info("=== Single seed {} -> {} ===", seed, seed_output_dir)
    result = run_baseline_experiment(seed_cfg, seed_output_dir, save_last_checkpoint=False)
    result["seed"] = seed
    logger.info("Seed {} complete. test_acc={}", seed, result.get("test_acc"))


def run_all_sequential(args: argparse.Namespace) -> None:
    """Train all seeds sequentially, then aggregate."""
    base_cfg = _load_config(args)
    seeds = fixed_seed_list(args.num_runs)
    output_dir = ensure_output_dir(args.output_dir)
    best_metric_key, test_metric_key = _metric_keys(base_cfg)

    logger.info("Base config: {}", args.base_config)
    logger.info("Overrides: {}", args.overrides or "(none)")
    logger.info("Output dir: {}", output_dir)
    logger.info("Seeds: {}", seeds)

    per_seed_results: list[dict] = []
    for seed in seeds:
        seed_cfg = clone_config(base_cfg, resolve=False)
        seed_cfg.training.seed = seed
        seed_output_dir = output_dir / f"seed_{seed}"
        logger.info("=== Seed {} -> {} ===", seed, seed_output_dir)
        result = run_baseline_experiment(seed_cfg, seed_output_dir, save_last_checkpoint=False)
        result["seed"] = seed
        per_seed_results.append(result)

    _write_summary(output_dir, args, per_seed_results, best_metric_key, test_metric_key)


def run_aggregate_only(args: argparse.Namespace) -> None:
    """Read per-seed metrics_summary.json files and write aggregate summary."""
    base_cfg = _load_config(args)
    seeds = fixed_seed_list(args.num_runs)
    output_dir = Path(args.output_dir)
    best_metric_key, test_metric_key = _metric_keys(base_cfg)

    per_seed_results: list[dict] = []
    for seed in seeds:
        metrics_path = output_dir / f"seed_{seed}" / "metrics_summary.json"
        if not metrics_path.exists():
            raise FileNotFoundError(
                f"Missing {metrics_path}. Seed {seed} may not have finished training."
            )
        with open(metrics_path) as f:
            result = json.load(f)
        result["seed"] = seed
        # Ensure output_dir is set for summary compatibility
        result.setdefault("output_dir", str(output_dir / f"seed_{seed}"))
        per_seed_results.append(result)

    _write_summary(output_dir, args, per_seed_results, best_metric_key, test_metric_key)


def _write_summary(
    output_dir: Path,
    args: argparse.Namespace,
    per_seed_results: list[dict],
    best_metric_key: str,
    test_metric_key: str,
) -> None:
    aggregate = aggregate_seed_metrics(
        per_seed_results,
        best_metric_key=best_metric_key,
        test_metric_key=test_metric_key,
    )

    summary_payload = {
        "source_config": str(Path(args.base_config).resolve()),
        "overrides": args.overrides or [],
        "fixed_seeds": [r["seed"] for r in per_seed_results],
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


def main() -> None:
    args = parse_args()

    if args.aggregate_only:
        run_aggregate_only(args)
    elif args.seed is not None:
        run_single_seed(args)
    else:
        run_all_sequential(args)


if __name__ == "__main__":
    main()
