"""
Robustness figure across encoders for a given EC level and split type.

Usage:
    python analysis/figures/plot_robustness.py --ec-level 3 --split random
    python analysis/figures/plot_robustness.py --ec-level 4 --split structure
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from scipy.stats import pointbiserialr

RESULTS_ROOT = Path("outputs/analysis/robustness")

ENCODERS = {
    "esm2_static": "ESM2",
    "gvp": "GVP",
    "gvp_esm": "GVP+ESM",
    "gearnet": "GearNet",
    "gearnet_esm": "GearNet+ESM",
}


def load_data(ec_level: int, split: str):
    all_dfs = []
    kappas = {}
    missing = []

    for key, label in ENCODERS.items():
        exp_dir = RESULTS_ROOT / f"ec_l{ec_level}_{split}_{key}_bioblobs"
        csv_path = exp_dir / "per_protein_metrics.csv"
        kappa_path = exp_dir / "prediction_kappa.json"

        if not csv_path.exists():
            missing.append(exp_dir.name)
            continue

        df = pd.read_csv(csv_path)
        df["encoder"] = label
        all_dfs.append(df)

        with open(kappa_path) as f:
            kappas[label] = json.load(f)["kappa_mean"]

    if missing:
        print(f"Warning: missing results for {missing}")

    df = pd.concat(all_dfs, ignore_index=True)
    encoder_order = [label for label in ENCODERS.values() if label in df["encoder"].unique()]
    return df, kappas, encoder_order


def plot(df, kappas, encoder_order, ec_level, split):
    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(12, 4.5), gridspec_kw={"width_ratios": [3, 2]}
    )

    n_enc = len(encoder_order)
    width = 0.35

    # Panel A: Violin plots of top1_jaccard and composite_jaccard
    jaccard_metrics = [
        ("top1_jaccard", "#ED7D31", "Top-1 Jaccard"),
        ("composite_jaccard", "#5B9BD5", "Top-3 Comp. Jaccard"),
    ]

    for mi, (metric, color, _label) in enumerate(jaccard_metrics):
        data = [df[df["encoder"] == enc][metric].dropna().values for enc in encoder_order]
        positions = [i + (mi - 0.5) * width for i in range(n_enc)]
        parts = ax_a.violinplot(
            data, positions=positions, widths=width * 0.9,
            showmedians=True, showextrema=False,
        )
        for pc in parts["bodies"]:
            pc.set_facecolor(color)
            pc.set_alpha(0.7)
        parts["cmedians"].set_color("black")

    ax_a.legend(
        handles=[Patch(facecolor=c, alpha=0.7, label=l) for _, c, l in jaccard_metrics],
        fontsize=9, loc="upper right",
    )
    ax_a.set_xticks(range(n_enc))
    ax_a.set_xticklabels(encoder_order, fontsize=10)
    ax_a.set_ylabel("Jaccard Similarity", fontsize=11)
    ax_a.set_title("A. Blob residue coverage agreement", fontsize=12, fontweight="bold", loc="left")
    ax_a.set_ylim(-0.05, 1.05)

    # Panel B: Grouped bar chart of pred_agree and kappa
    means_pred = [df[df["encoder"] == enc]["pred_agree"].mean() for enc in encoder_order]
    means_kappa = [kappas[enc] for enc in encoder_order]

    bar_width = 0.3
    x = range(n_enc)

    bars_pred = ax_b.bar(
        [xi - bar_width / 2 for xi in x], means_pred, bar_width,
        label="Pred Agree", color="#5B9BD5", edgecolor="white", linewidth=0.5,
    )
    bars_kappa = ax_b.bar(
        [xi + bar_width / 2 for xi in x], means_kappa, bar_width,
        label="Kappa", color="#70AD47", edgecolor="white", linewidth=0.5,
    )
    for bars in [bars_pred, bars_kappa]:
        for bar in bars:
            ax_b.text(
                bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=8,
            )

    ax_b.set_xticks(list(x))
    ax_b.set_xticklabels(encoder_order, fontsize=10)
    ax_b.set_ylabel("Score", fontsize=11)
    ax_b.set_title("B. Prediction agreement", fontsize=12, fontweight="bold", loc="left")
    ax_b.set_ylim(0, 1.15)
    ax_b.legend(fontsize=9, loc="lower right")

    fig.suptitle(f"EC Level {ec_level} — {split} split", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()

    stem = f"fig_robustness_ec_l{ec_level}_{split}"
    out_path = RESULTS_ROOT / f"{stem}.png"
    fig.savefig(out_path, bbox_inches="tight", dpi=150)
    print(f"Saved: {out_path}")
    plt.close()


def plot_pred_agree_vs_jaccard(df, kappas, encoder_order, ec_level, split):
    """Two-panel figure: (A) prediction agreement bars, (B) composite Jaccard
    violins split by agree/disagree, with point-biserial correlation."""
    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [2, 3]},
    )

    n_enc = len(encoder_order)

    # ── Panel A: prediction agreement bar chart (same as main figure) ───
    means_pred = [df[df["encoder"] == enc]["pred_agree"].mean() for enc in encoder_order]
    means_kappa = [kappas[enc] for enc in encoder_order]

    bar_width = 0.3
    x = range(n_enc)
    bars_pred = ax_a.bar(
        [xi - bar_width / 2 for xi in x], means_pred, bar_width,
        label="Pred Agree", color="#5B9BD5", edgecolor="white", linewidth=0.5,
    )
    bars_kappa = ax_a.bar(
        [xi + bar_width / 2 for xi in x], means_kappa, bar_width,
        label="Kappa", color="#70AD47", edgecolor="white", linewidth=0.5,
    )
    for bars in [bars_pred, bars_kappa]:
        for bar in bars:
            ax_a.text(
                bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=8,
            )
    ax_a.set_xticks(list(x))
    ax_a.set_xticklabels(encoder_order, fontsize=10)
    ax_a.set_ylabel("Score", fontsize=11)
    ax_a.set_title("A. Prediction agreement", fontsize=12, fontweight="bold", loc="left")
    ax_a.set_ylim(0, 1.15)
    ax_a.legend(fontsize=9, loc="lower right")

    # ── Panel B: composite Jaccard split by agree / disagree ────────────
    width = 0.35
    colors = {"Agree": "#70AD47", "Disagree": "#ED7D31"}

    for ei, enc in enumerate(encoder_order):
        enc_df = df[df["encoder"] == enc]
        groups = {
            "Agree": enc_df.loc[enc_df["pred_agree"] == 1.0, "composite_jaccard"].dropna().values,
            "Disagree": enc_df.loc[enc_df["pred_agree"] == 0.0, "composite_jaccard"].dropna().values,
        }

        for gi, (label, vals) in enumerate(groups.items()):
            if len(vals) == 0:
                continue
            pos = [ei + (gi - 0.5) * width]
            parts = ax_b.violinplot(
                [vals], positions=pos, widths=width * 0.85,
                showmedians=True, showextrema=False,
            )
            for pc in parts["bodies"]:
                pc.set_facecolor(colors[label])
                pc.set_alpha(0.7)
            parts["cmedians"].set_color("black")
            med = float(np.median(vals))
            ax_b.text(
                pos[0], 1.03, f"{med:.2f}",
                ha="center", va="bottom", fontsize=8,
            )

        # Point-biserial correlation
        valid = enc_df[["pred_agree", "composite_jaccard"]].dropna()
        if valid["pred_agree"].nunique() == 2 and len(valid) > 2:
            r, p = pointbiserialr(valid["pred_agree"], valid["composite_jaccard"])
            sig = "*" if p < 0.05 else ""
            n_agree = len(groups["Agree"])
            n_disagree = len(groups["Disagree"])
            ax_b.text(
                ei, -0.18, f"r={r:.2f}{sig}\n({n_agree}/{n_disagree})",
                ha="center", fontsize=7.5, style="italic",
            )

    ax_b.legend(
        handles=[Patch(facecolor=c, alpha=0.7, label=l) for l, c in colors.items()],
        fontsize=9, loc="upper right",
    )
    ax_b.set_xticks(range(n_enc))
    ax_b.set_xticklabels(encoder_order, fontsize=10)
    ax_b.set_ylabel("Composite Jaccard (top-3 blobs)", fontsize=11)
    ax_b.set_title(
        "B. Top-3 blob spatial consistency by prediction agreement",
        fontsize=12, fontweight="bold", loc="left",
    )
    ax_b.set_ylim(-0.25, 1.2)
    ax_b.axhline(0, color="grey", linewidth=0.5, linestyle="--")

    fig.suptitle(
        f"EC Level {ec_level} — {split} split", fontsize=13, fontweight="bold", y=1.02,
    )
    plt.tight_layout()

    stem = f"fig_pred_agree_vs_jaccard_ec_l{ec_level}_{split}"
    out_path = RESULTS_ROOT / f"{stem}.png"
    fig.savefig(out_path, bbox_inches="tight", dpi=150)
    print(f"Saved: {out_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Plot robustness metrics across encoders.")
    parser.add_argument("--ec-level", type=int, required=True, choices=[3, 4], help="EC level (3 or 4)")
    parser.add_argument("--split", required=True, choices=["random", "structure"], help="Split type")
    args = parser.parse_args()

    df, kappas, encoder_order = load_data(args.ec_level, args.split)
    plot(df, kappas, encoder_order, args.ec_level, args.split)
    plot_pred_agree_vs_jaccard(df, kappas, encoder_order, args.ec_level, args.split)


if __name__ == "__main__":
    main()
