"""
Run blob robustness analysis comparing interpretability exports across seed runs.

Two modes:

  1. Auto mode (recommended): pass a seed_eval directory. The script reads
     summary.json, auto-discovers checkpoints/configs for each seed, runs
     the interpretability export, then compares blob assignments.

       python bioblobs/analysis/run_blob_robustness.py \
           --seed-eval-dir outputs/mil/.../seed_eval/best_of_... \
           --split val \
           --output-dir outputs/analysis/robustness/

  2. Manual mode: pass pre-computed export directories directly.

       python bioblobs/analysis/run_blob_robustness.py \
           --export-dirs path/seed_0_exports path/seed_1_exports \
           --split val \
           --output-dir outputs/analysis/robustness/
"""

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from bioblobs.analysis.blob_robustness import run_robustness_analysis


def _discover_seeds_from_summary(seed_eval_dir: str) -> list[dict]:
    """Read summary.json and return per-seed info with checkpoint/config paths."""
    seed_eval_path = Path(seed_eval_dir).resolve()
    summary_path = seed_eval_path / "summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"summary.json not found in {seed_eval_path}")

    with open(summary_path) as f:
        summary = json.load(f)

    seeds = []
    for result in summary["per_seed_results"]:
        seed_dir = Path(result["output_dir"])
        if not seed_dir.is_absolute():
            seed_dir = REPO_ROOT / seed_dir

        checkpoint = Path(result["best_checkpoint_path"])
        if not checkpoint.is_absolute():
            checkpoint = REPO_ROOT / checkpoint

        config = seed_dir / "resolved_config.yaml"

        seeds.append({
            "seed": result["seed"],
            "seed_dir": seed_dir,
            "checkpoint": checkpoint,
            "config": config,
        })

    return seeds


def _run_exports(seeds: list[dict], output_dir: Path, split: str, device: str) -> list[str]:
    """Run interpretability export for each seed and return export directories."""
    from bioblobs.analysis.posthoc_blob_interpretability import (
        export_dataset_interpretability,
    )

    export_dirs = []
    for info in seeds:
        seed_label = f"seed_{info['seed']}"
        export_dir = output_dir / "exports" / seed_label

        index_path = export_dir / split / "index.csv"
        if index_path.exists():
            print(f"  {seed_label}: export already exists at {export_dir}, skipping.")
            export_dirs.append(str(export_dir))
            continue

        print(f"  {seed_label}: exporting from {info['checkpoint'].name} ...")
        if not info["checkpoint"].exists():
            raise FileNotFoundError(f"Checkpoint not found: {info['checkpoint']}")
        if not info["config"].exists():
            raise FileNotFoundError(f"Config not found: {info['config']}")

        export_dataset_interpretability(
            checkpoint_path=str(info["checkpoint"]),
            config_path=str(info["config"]),
            splits=[split],
            output_dir=str(export_dir),
            device=device,
            browser_sample_size=999999,
        )
        export_dirs.append(str(export_dir))

    return export_dirs


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare blob assignments across seed runs to measure reproducibility."
    )

    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--seed-eval-dir",
        help="Path to a seed_eval directory (contains summary.json + seed_0/1/2). "
        "Auto-discovers checkpoints, runs interpretability export, then compares.",
    )
    source.add_argument(
        "--export-dirs",
        nargs="+",
        help="Paths to pre-computed interpretability export directories (one per seed).",
    )

    parser.add_argument(
        "--split",
        default="val",
        help="Dataset split to analyze (default: val).",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory to write robustness analysis outputs.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Device for interpretability export inference (default: auto).",
    )
    parser.add_argument(
        "--skip-export",
        action="store_true",
        help="With --seed-eval-dir: skip the export step, assume exports already exist "
        "in {output-dir}/exports/seed_*/.",
    )
    parser.add_argument(
        "--seed-labels",
        nargs="+",
        default=None,
        help="Human-readable labels for each seed (e.g., seed_0 seed_1 seed_2).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)

    if args.seed_eval_dir:
        seeds = _discover_seeds_from_summary(args.seed_eval_dir)
        print(f"Discovered {len(seeds)} seeds from {args.seed_eval_dir}")
        for info in seeds:
            print(f"  seed {info['seed']}: {info['checkpoint'].name}")

        if args.skip_export:
            export_dirs = [
                str(output_dir / "exports" / f"seed_{info['seed']}")
                for info in seeds
            ]
        else:
            print(f"\nRunning interpretability exports (split={args.split}) ...")
            export_dirs = _run_exports(seeds, output_dir, args.split, args.device)

        seed_labels = [f"seed_{info['seed']}" for info in seeds]
    else:
        export_dirs = args.export_dirs
        seed_labels = args.seed_labels

    print(f"\nRunning robustness comparison across {len(export_dirs)} seeds ...")
    summary = run_robustness_analysis(
        export_dirs=export_dirs,
        split=args.split,
        output_dir=str(output_dir),
        seed_labels=seed_labels,
    )
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
