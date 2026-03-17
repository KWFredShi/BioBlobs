"""
Run dataset-level EC ProteinShake post-hoc interpretability export.
"""

import argparse
import json

from bioblobs.analysis.posthoc_blob_interpretability import (
    export_dataset_interpretability,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Export EC ProteinShake MIL interpretability artifacts and browser."
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Path to the Hydra config used for the model definition.",
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Path to the trained Lightning checkpoint.",
    )
    parser.add_argument(
        "--splits",
        choices=["train", "val"],
        nargs="+",
        default=["train", "val"],
        help="EC ProteinShake splits to export.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory to write JSON and HTML interpretability outputs.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Device for inference: auto, cpu, cuda, or cuda:N.",
    )
    parser.add_argument(
        "--browser-sample-size",
        type=int,
        default=100,
        help="Maximum number of structures to sample per split in the browser.",
    )
    parser.add_argument(
        "--browser-sample-seed",
        type=int,
        default=0,
        help="Deterministic random seed used for browser sampling.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    summary = export_dataset_interpretability(
        checkpoint_path=args.checkpoint,
        config_path=args.config,
        splits=args.splits,
        output_dir=args.output_dir,
        device=args.device,
        browser_sample_size=args.browser_sample_size,
        browser_sample_seed=args.browser_sample_seed,
    )

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
