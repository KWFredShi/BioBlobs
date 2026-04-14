"""
Orchestrator for the semi-supervised consistency experiment.

Runs:
  1. pretrain_joint.py once (joint pretraining on 10% pooled VenusX).
  2. main_train_pooled.py 3 times with pretrained init (seeds 0, 1, 2).
  3. main_train_pooled.py 3 times from random init  (seeds 0, 1, 2).
  4. Posthoc interpretability export for all 6 runs.
  5. Blob robustness analysis on each group.
  6. Comparison summary.

Usage:
    python scripts/run_semisupervised_experiment.py \
        --output-dir ./outputs/semisupervised_v1 \
        --main-epochs 80 \
        --num-seeds 3
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))


def run(cmd, cwd=REPO_ROOT, capture=False):
    print(f"\n$ {' '.join(map(str, cmd))}", flush=True)
    if capture:
        result = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True)
        sys.stdout.write(result.stdout)
        sys.stderr.write(result.stderr)
        if result.returncode != 0:
            raise RuntimeError(f"Command failed: {cmd}")
        return (result.stdout or "") + "\n" + (result.stderr or "")
    else:
        result = subprocess.run(cmd, cwd=str(cwd))
        if result.returncode != 0:
            raise RuntimeError(f"Command failed: {cmd}")
        return None


def find_num_classes(pretrain_log: str) -> int:
    """Extract num_classes from pretrain log line: 'Pooled X InterPro classes ...'"""
    m = re.search(r"Pooled\s+(\d+)\s+InterPro classes", pretrain_log)
    if not m:
        raise RuntimeError("Could not find pooled num_classes in pretrain log")
    return int(m.group(1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--main-epochs", type=int, default=80)
    parser.add_argument("--main-batch-size", type=int, default=128)
    parser.add_argument("--main-lr", type=float, default=1e-3)
    parser.add_argument("--num-seeds", type=int, default=3)
    parser.add_argument("--skip-pretrain", action="store_true",
                        help="Skip Phase 1 (assumes pretrained checkpoint already exists).")
    parser.add_argument("--pretrained-ckpt", default=None,
                        help="Override path to pretrained checkpoint (if --skip-pretrain).")
    parser.add_argument("--pooled-splits", default=None,
                        help="Override path to pre-computed pooled splits.")
    parser.add_argument("--num-classes", type=int, default=None,
                        help="Override num_classes (when --skip-pretrain).")
    parser.add_argument("--pretrain-overrides", nargs="*", default=[],
                        help="Hydra overrides forwarded to pretrain_joint.py.")
    args = parser.parse_args()

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    pretrain_dir = output_dir / "pretrain"
    pretrain_dir.mkdir(parents=True, exist_ok=True)
    pretrain_ckpt_path = args.pretrained_ckpt or str(pretrain_dir / "checkpoint.pt")
    pooled_splits_path = args.pooled_splits or str(pretrain_dir / "pooled_splits.pt")

    # ── Phase 1: joint pretraining ─────────────────────────────────────
    if args.skip_pretrain:
        if not args.num_classes:
            raise ValueError("Provide --num-classes when --skip-pretrain")
        num_classes = args.num_classes
    else:
        cmd = [
            "python", "pretrain_joint.py",
            f"pretrain.checkpoint_path={pretrain_ckpt_path}",
        ] + list(args.pretrain_overrides)
        log = run(cmd, capture=True)
        num_classes = find_num_classes(log)
        # The pretrain script saves pooled_splits next to the checkpoint
        pooled_splits_path = str(Path(pretrain_ckpt_path).parent / "pooled_splits.pt")

    print(f"\n[orchestrator] num_classes = {num_classes}")
    print(f"[orchestrator] pooled_splits = {pooled_splits_path}")
    print(f"[orchestrator] pretrained_ckpt = {pretrain_ckpt_path}")

    # ── Phase 2: main training ─────────────────────────────────────────
    seed_dirs_by_group: dict[str, list[Path]] = {"no_pretrain": [], "pretrain": []}
    for group_name, ckpt in [("no_pretrain", None), ("pretrain", pretrain_ckpt_path)]:
        for seed in range(args.num_seeds):
            seed_dir = output_dir / group_name / f"seed_{seed}" / "train"
            seed_dir.mkdir(parents=True, exist_ok=True)
            resolved_cfg = str(Path(pretrain_ckpt_path).parent / "resolved_config.yaml")
            cmd = [
                "python", "main_train_pooled.py",
                "--pooled-splits", pooled_splits_path,
                "--num-classes", str(num_classes),
                "--seed", str(seed),
                "--epochs", str(args.main_epochs),
                "--batch-size", str(args.main_batch_size),
                "--lr", str(args.main_lr),
                "--output-dir", str(seed_dir),
                "--config-template", resolved_cfg,
            ]
            if ckpt:
                cmd.extend(["--pretrain-ckpt", ckpt])
            run(cmd)
            seed_dirs_by_group[group_name].append(seed_dir)

    # ── Phase 3: interpretability export ───────────────────────────────
    pooled_token_map = str(Path(pretrain_ckpt_path).parent / "pooled_token_map.json")
    export_dirs_by_group: dict[str, list[Path]] = {"no_pretrain": [], "pretrain": []}
    for group_name in ("no_pretrain", "pretrain"):
        for i, seed_dir in enumerate(seed_dirs_by_group[group_name]):
            ckpts = list(seed_dir.glob("best-*.ckpt"))
            if not ckpts:
                raise FileNotFoundError(f"No checkpoint in {seed_dir}")
            export_dir = output_dir / group_name / f"seed_{i}" / "exports"
            run([
                "python", "scripts/export_pooled_interpretability.py",
                "--config", str(seed_dir / "resolved_config.yaml"),
                "--checkpoint", str(ckpts[0]),
                "--pooled-splits", pooled_splits_path,
                "--token-map", pooled_token_map,
                "--num-classes", str(num_classes),
                "--split", "main_val",
                "--output-dir", str(export_dir),
                "--device", "auto",
            ])
            export_dirs_by_group[group_name].append(export_dir)

    # ── Phase 4: robustness analysis ───────────────────────────────────
    from bioblobs.analysis.blob_robustness import run_robustness_analysis

    results = {}
    for group_name in ("no_pretrain", "pretrain"):
        rob_dir = output_dir / group_name / "robustness"
        rob_dir.mkdir(parents=True, exist_ok=True)
        results[group_name] = run_robustness_analysis(
            export_dirs=[str(d) for d in export_dirs_by_group[group_name]],
            split="val",
            output_dir=str(rob_dir),
            seed_labels=[f"seed_{i}" for i in range(args.num_seeds)],
        )

    summary_path = output_dir / "comparison.json"
    summary_path.write_text(json.dumps(results, indent=2, default=str))

    # ── Print comparison ───────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("Comparison Summary")
    print("=" * 70)
    a = results["no_pretrain"].get("aggregate", {}).get("overall", {})
    b = results["pretrain"].get("aggregate", {}).get("overall", {})
    print(f"\n{'Metric':<25} {'no_pretrain':>12} {'pretrain':>12} {'Δ':>10}")
    print("-" * 62)
    for key in ("pred_agree", "top1_jaccard", "composite_jaccard"):
        if key in a and key in b:
            va = a[key].get("mean") if isinstance(a[key], dict) else a[key]
            vb = b[key].get("mean") if isinstance(b[key], dict) else b[key]
            arrow = "↑" if vb > va else ("↓" if vb < va else "=")
            print(f"{key:<25} {va:>12.4f} {vb:>12.4f} {vb - va:>+9.4f} {arrow}")

    ka = results["no_pretrain"].get("prediction_kappa", {}).get("kappa_mean", 0)
    kb = results["pretrain"].get("prediction_kappa", {}).get("kappa_mean", 0)
    print(f"{'kappa_mean':<25} {ka:>12.4f} {kb:>12.4f} {kb - ka:>+9.4f}")
    print(f"\nFull summary: {summary_path}")


if __name__ == "__main__":
    main()
