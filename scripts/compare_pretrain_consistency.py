"""
Compare blob consistency across seeds with and without pretrained seed selector.

Trains MIL models with the BioBlobsPartitioner under two conditions:
  - no_pretrain: partitioners.pretrain_checkpoint=null (random init)
  - pretrain:    partitioners.pretrain_checkpoint=<path to pretrained ckpt>

For each condition, trains N seeds, exports interpretability artifacts,
and runs the blob robustness analysis. Prints a side-by-side comparison.

Usage:
    python scripts/compare_pretrain_consistency.py \
        --pretrain-ckpt ./pretrained/seed_selector_act_v3.pt \
        --num-seeds 3 \
        --epochs 10 \
        --output-dir ./outputs/consistency_comparison
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))


def run_training(
    seed: int,
    output_dir: Path,
    pretrain_ckpt: str | None,
    epochs: int,
    batch_size: int,
    ec_level: int,
) -> tuple[Path, Path]:
    """Train one MIL model. Returns (checkpoint_path, training_output_dir)."""
    cmd = [
        "python", "run_bioblobs_mil.py",
        "--config-name", "config_mil",
        "partitioners=bioblobs",
        f"training.seed={seed}",
        f"training.epochs={epochs}",
        f"training.batch_size={batch_size}",
        f"datasets.ec_level={ec_level}",
        "wandb.use_wandb=false",
    ]

    if pretrain_ckpt:
        cmd.append(f"partitioners.pretrain_checkpoint={pretrain_ckpt}")

    print(f"  seed={seed} ... ", flush=True)
    print(f"    cmd: {' '.join(cmd)}")

    # Capture stdout to find the output directory the runner actually used.
    result = subprocess.run(
        cmd, cwd=str(REPO_ROOT),
        capture_output=True, text=True,
    )
    sys.stdout.write(result.stdout)
    sys.stderr.write(result.stderr)
    if result.returncode != 0:
        raise RuntimeError(f"Training failed for seed {seed}")

    # Parse training output dir (loguru writes to stderr)
    import re
    combined = (result.stdout or "") + "\n" + (result.stderr or "")
    match = re.search(r"Output directory:\s+(\S+)", combined)
    if match:
        train_dir = Path(match.group(1))
    else:
        raise RuntimeError(f"Could not locate training output directory for seed {seed}")

    ckpts = list(train_dir.glob("best-*.ckpt"))
    if not ckpts:
        raise FileNotFoundError(f"No best checkpoint found in {train_dir}")
    return ckpts[0], train_dir


def run_interpretability_export(
    checkpoint: Path,
    config: Path,
    export_dir: Path,
    split: str,
) -> Path:
    """Export interpretability artifacts from a trained checkpoint."""
    cmd = [
        "python", "run_posthoc_interpretability.py",
        "--config", str(config),
        "--checkpoint", str(checkpoint),
        "--splits", split,
        "--output-dir", str(export_dir),
        "--device", "auto",
        "--browser-sample-size", "999999",
    ]
    result = subprocess.run(cmd, cwd=str(REPO_ROOT))
    if result.returncode != 0:
        raise RuntimeError(f"Interpretability export failed for {checkpoint}")
    return export_dir


def run_robustness(export_dirs: list[Path], split: str, output_dir: Path):
    """Run blob robustness analysis across exports."""
    from bioblobs.analysis.blob_robustness import run_robustness_analysis

    summary = run_robustness_analysis(
        export_dirs=[str(d) for d in export_dirs],
        split=split,
        output_dir=str(output_dir),
        seed_labels=[f"seed_{i}" for i in range(len(export_dirs))],
    )
    return summary


def train_and_export_group(
    group_name: str,
    num_seeds: int,
    pretrain_ckpt: str | None,
    base_output: Path,
    epochs: int,
    batch_size: int,
    ec_level: int,
    split: str,
) -> list[Path]:
    """Train N seeds under one condition and return list of export dirs."""
    print(f"\n{'=' * 70}")
    print(f"Training group: {group_name}  (pretrain_ckpt: {pretrain_ckpt})")
    print("=" * 70)

    export_dirs: list[Path] = []
    for seed in range(num_seeds):
        _ctx_dir = base_output / group_name / f"seed_{seed}"
        _ctx_dir.mkdir(parents=True, exist_ok=True)
        ckpt, train_dir = run_training(
            seed=seed,
            output_dir=_ctx_dir,
            pretrain_ckpt=pretrain_ckpt,
            epochs=epochs,
            batch_size=batch_size,
            ec_level=ec_level,
        )

        config_path = train_dir / "resolved_config.yaml"
        export_dir = base_output / group_name / f"seed_{seed}" / "exports"
        if config_path.exists():
            run_interpretability_export(ckpt, config_path, export_dir, split)
            export_dirs.append(export_dir)
        else:
            print(f"  WARNING: no resolved config found at {config_path}; skipping export")

    return export_dirs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pretrain-ckpt", required=True, help="Path to pretrained seed selector checkpoint")
    parser.add_argument("--num-seeds", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--ec-level", type=int, default=1)
    parser.add_argument("--split", default="val")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--skip-no-pretrain", action="store_true", help="Only run pretrained group")
    parser.add_argument("--skip-pretrain", action="store_true", help="Only run no-pretrain group")
    args = parser.parse_args()

    base_output = Path(args.output_dir).resolve()
    base_output.mkdir(parents=True, exist_ok=True)

    results: dict[str, dict] = {}

    # ── No-pretrain baseline ────────────────────────────────────────────
    if not args.skip_no_pretrain:
        exports = train_and_export_group(
            "no_pretrain",
            num_seeds=args.num_seeds,
            pretrain_ckpt=None,
            base_output=base_output,
            epochs=args.epochs,
            batch_size=args.batch_size,
            ec_level=args.ec_level,
            split=args.split,
        )
        print(f"\n── Robustness analysis for no_pretrain ──")
        results["no_pretrain"] = run_robustness(
            exports, args.split, base_output / "no_pretrain" / "robustness"
        )

    # ── Pretrain ────────────────────────────────────────────────────────
    if not args.skip_pretrain:
        exports = train_and_export_group(
            "pretrain",
            num_seeds=args.num_seeds,
            pretrain_ckpt=args.pretrain_ckpt,
            base_output=base_output,
            epochs=args.epochs,
            batch_size=args.batch_size,
            ec_level=args.ec_level,
            split=args.split,
        )
        print(f"\n── Robustness analysis for pretrain ──")
        results["pretrain"] = run_robustness(
            exports, args.split, base_output / "pretrain" / "robustness"
        )

    # ── Comparison ──────────────────────────────────────────────────────
    print(f"\n{'=' * 70}")
    print("Comparison Summary")
    print("=" * 70)

    summary_path = base_output / "comparison.json"
    with open(summary_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"Full comparison written to {summary_path}")

    if "no_pretrain" in results and "pretrain" in results:
        a = results["no_pretrain"].get("aggregate", {}).get("overall", {})
        b = results["pretrain"].get("aggregate", {}).get("overall", {})
        print(f"\n{'Metric':<25} {'no_pretrain':>12} {'pretrain':>12} {'Δ':>8}")
        print("-" * 60)
        for key in ("pred_agree_mean", "top1_jaccard_mean", "composite_jaccard_mean"):
            if key in a and key in b:
                va, vb = a[key], b[key]
                delta = vb - va
                arrow = "↑" if delta > 0 else ("↓" if delta < 0 else "=")
                print(f"{key:<25} {va:>12.4f} {vb:>12.4f} {delta:>+7.4f} {arrow}")


if __name__ == "__main__":
    main()
