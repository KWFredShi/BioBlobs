"""Plot pretraining loss curves from a log file."""

import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt


def parse_log(log_path: str):
    pattern = re.compile(
        r"Epoch\s+(\d+)/\d+\s+\|.*?train_loss:\s+([\d.]+)\s+\|\s+val_loss:\s+([\d.]+)\s+\|\s+seed_precision@\d+:\s+([\d.]+)"
    )
    epochs, train, val, prec = [], [], [], []
    with open(log_path) as f:
        for line in f:
            m = pattern.search(line)
            if m:
                epochs.append(int(m.group(1)))
                train.append(float(m.group(2)))
                val.append(float(m.group(3)))
                prec.append(float(m.group(4)))
    return epochs, train, val, prec


def main(log_path: str, out_path: str = "pretrain_loss.png"):
    epochs, train, val, prec = parse_log(log_path)

    if not epochs:
        print(f"No training data found in {log_path}")
        sys.exit(1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(epochs, train, label="train_loss", marker=".", alpha=0.7)
    ax1.plot(epochs, val, label="val_loss", marker=".", alpha=0.7)
    best_val_epoch = epochs[val.index(min(val))]
    ax1.axvline(best_val_epoch, color="red", linestyle="--", alpha=0.4,
                label=f"best val @ ep {best_val_epoch}")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("loss")
    ax1.set_title("Pretraining loss (alignment + β·spread)")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(epochs, prec, label="seed_precision@5", color="green", marker=".", alpha=0.7)
    ax2.axhline(1 / 60, color="gray", linestyle=":", alpha=0.5, label="random baseline (~1.7%)")
    ax2.set_xlabel("epoch")
    ax2.set_ylabel("precision")
    ax2.set_title("Seed selector precision on val set")
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    print(f"Saved plot to {out_path}")
    print(f"  Best val_loss: {min(val):.4f} at epoch {best_val_epoch}")
    print(f"  Best seed_precision@5: {max(prec):.4f}")
    print(f"  Final epoch: {epochs[-1]}")


if __name__ == "__main__":
    log_path = sys.argv[1] if len(sys.argv) > 1 else \
        "/tmp/claude-854399/-home-shik2-BioBlobs/0a8a8f27-392a-410f-9eb0-bac7814118aa/tasks/bo74t7bsi.output"
    out_path = sys.argv[2] if len(sys.argv) > 2 else \
        "/home/shik2/BioBlobs/outputs/pretrain/pretrain_loss_v2.png"
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    main(log_path, out_path)
