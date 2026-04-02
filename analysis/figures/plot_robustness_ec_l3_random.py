"""
Robustness figure for EC Level 3, random split, across 5 encoders.

Panel A: Violin plots of top1_jaccard and composite_jaccard per encoder.
Panel B: Grouped bar chart of pred_agree (mean) and kappa per encoder.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

RESULTS_ROOT = Path("outputs/analysis/robustness")

ENCODERS = {
    "esm2_static": "ESM2",
    "gvp": "GVP",
    "gvp_esm": "GVP+ESM",
    "gearnet": "GearNet",
    "gearnet_esm": "GearNet+ESM",
}

# ── Load data ────────────────────────────────────────────────────────────

all_dfs = []
kappas = {}

for key, label in ENCODERS.items():
    exp_dir = RESULTS_ROOT / f"ec_l3_random_{key}_bioblobs"
    df = pd.read_csv(exp_dir / "per_protein_metrics.csv")
    df["encoder"] = label
    all_dfs.append(df)

    with open(exp_dir / "prediction_kappa.json") as f:
        kappas[label] = json.load(f)["kappa_mean"]

df = pd.concat(all_dfs, ignore_index=True)
encoder_order = list(ENCODERS.values())

# ── Figure ───────────────────────────────────────────────────────────────

fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(12, 4.5), gridspec_kw={"width_ratios": [3, 2]})

# Panel A: Violin plots of top1_jaccard and composite_jaccard
jaccard_metrics = [("top1_jaccard", "#ED7D31"), ("composite_jaccard", "#5B9BD5")]
n_enc = len(encoder_order)
width = 0.35

for mi, (metric, color) in enumerate(jaccard_metrics):
    data = [df[df["encoder"] == enc][metric].dropna().values for enc in encoder_order]
    positions = [i + (mi - 0.5) * width for i in range(n_enc)]
    parts = ax_a.violinplot(data, positions=positions, widths=width * 0.9,
                            showmedians=True, showextrema=False)
    for pc in parts["bodies"]:
        pc.set_facecolor(color)
        pc.set_alpha(0.7)
    parts["cmedians"].set_color("black")

# Legend for panel A
from matplotlib.patches import Patch
ax_a.legend(handles=[Patch(facecolor="#ED7D31", alpha=0.7, label="Top-1 Jaccard"),
                      Patch(facecolor="#5B9BD5", alpha=0.7, label="Composite Jaccard")],
            fontsize=9, loc="upper right")

ax_a.set_xticks(range(n_enc))
ax_a.set_xticklabels(encoder_order, fontsize=10)
ax_a.set_ylabel("Jaccard Similarity", fontsize=11)
ax_a.set_title("A. Blob residue coverage agreement", fontsize=12, fontweight="bold", loc="left")
ax_a.set_ylim(-0.05, 1.05)

# Panel B: Grouped bar chart of pred_agree and kappa
metrics = ["pred_agree", "kappa"]
metric_labels = ["Pred Agree", "Kappa"]
colors = ["#5B9BD5", "#70AD47"]

means = {}
means["pred_agree"] = [df[df["encoder"] == enc]["pred_agree"].mean() for enc in encoder_order]
means["kappa"] = [kappas[enc] for enc in encoder_order]

x = range(n_enc)
bar_width = 0.3
offsets = [-bar_width / 2, bar_width / 2]

for i, (metric, label, color) in enumerate(zip(metrics, metric_labels, colors)):
    positions = [xi + offsets[i] for xi in x]
    bars = ax_b.bar(positions, means[metric], bar_width, label=label, color=color, edgecolor="white", linewidth=0.5)
    for bar, val in zip(bars, means[metric]):
        ax_b.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                  f"{val:.2f}", ha="center", va="bottom", fontsize=8)

ax_b.set_xticks(list(x))
ax_b.set_xticklabels(encoder_order, fontsize=10)
ax_b.set_ylabel("Score", fontsize=11)
ax_b.set_title("B. Prediction agreement", fontsize=12, fontweight="bold", loc="left")
ax_b.set_ylim(0, 1.15)
ax_b.legend(fontsize=9, loc="lower right")

plt.tight_layout()

out_path = Path("outputs/analysis/robustness/fig_robustness_ec_l3_random.pdf")
fig.savefig(out_path, bbox_inches="tight", dpi=150)
fig.savefig(out_path.with_suffix(".png"), bbox_inches="tight", dpi=150)
print(f"Saved: {out_path} and {out_path.with_suffix('.png')}")
plt.close()
