"""
Run post-hoc blob interpretability export for MIL-based BioBlobs models.
"""

import argparse
import json

from bioblobs.analysis.posthoc_blob_interpretability import (
    export_dataset_interpretability,
    export_single_protein_interpretability,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Export post-hoc MIL blob interpretability artifacts."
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
        "--mode",
        choices=["dataset", "single"],
        required=True,
        help="Run against dataset splits or a single local PDB.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "test"],
        help="Dataset splits to export in dataset mode.",
    )
    parser.add_argument(
        "--pdb",
        help="Path to a local PDB file for single-protein mode.",
    )
    parser.add_argument(
        "--protein-id",
        help="Optional protein identifier override for single-protein mode.",
    )
    parser.add_argument(
        "--true-label",
        type=int,
        help="Optional true label index for single-protein mode.",
    )
    parser.add_argument(
        "--top-k-blobs",
        type=int,
        default=5,
        help="Top-k blobs to visualize in generated HTML figures.",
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
    return parser.parse_args()


def main():
    args = parse_args()
    if args.mode == "dataset":
        summary = export_dataset_interpretability(
            checkpoint_path=args.checkpoint,
            config_path=args.config,
            splits=args.splits,
            output_dir=args.output_dir,
            device=args.device,
            top_k_blobs=args.top_k_blobs,
        )
    else:
        if not args.pdb:
            raise ValueError("--pdb is required when --mode single")
        summary = export_single_protein_interpretability(
            checkpoint_path=args.checkpoint,
            config_path=args.config,
            pdb_path=args.pdb,
            output_dir=args.output_dir,
            protein_id=args.protein_id,
            true_label=args.true_label,
            device=args.device,
            top_k_blobs=args.top_k_blobs,
        )

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
