"""Precompute and validate static ESM2 caches without running training."""

from __future__ import annotations

import argparse

from loguru import logger

from bioblobs.datasets import get_dataset
from bioblobs.training.baseline_runner import compose_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compose a baseline config and precompute static ESM2 caches.",
    )
    parser.add_argument(
        "--config-name",
        default="baseline_example",
        help="Hydra config name to compose before building the dataset cache.",
    )
    parser.add_argument(
        "--compose-override",
        action="append",
        default=[],
        dest="compose_overrides",
        help="Hydra override applied during config composition. Repeat as needed.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = compose_config(args.config_name, overrides=args.compose_overrides)
    cfg.wandb.use_wandb = False

    logger.info("Preparing static encoder cache with config {}", args.config_name)
    if args.compose_overrides:
        logger.info("Compose overrides: {}", args.compose_overrides)

    train_dataset, val_dataset, test_dataset, num_classes = get_dataset(cfg)
    logger.success(
        "Cache preparation complete: train={}, val={}, test={}, num_classes={}",
        len(train_dataset),
        len(val_dataset),
        len(test_dataset),
        num_classes,
    )


if __name__ == "__main__":
    main()
