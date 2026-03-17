"""Baseline BioBlobs Lightning training entrypoint."""

from __future__ import annotations

import hydra
from loguru import logger
from omegaconf import DictConfig

from bioblobs.experiments import build_single_run_output_dir
from bioblobs.training.baseline_runner import run_baseline_experiment


@hydra.main(version_base="1.1", config_path="conf", config_name="baseline_example")
def main(cfg: DictConfig) -> None:
    """Run a single baseline training job."""
    print("=" * 70)
    logger.info("BioBlobs Lightning Training")
    print("=" * 70)

    output_dir = build_single_run_output_dir("outputs", cfg)
    run_baseline_experiment(cfg, output_dir)


if __name__ == "__main__":
    main()
