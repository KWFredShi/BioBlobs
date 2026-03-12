"""MIL BioBlobs training entrypoint using the shared baseline runner."""

from __future__ import annotations

import hydra
from hydra.core.hydra_config import HydraConfig
from loguru import logger
from omegaconf import DictConfig

from bioblobs.training.baseline_runner import run_baseline_experiment


@hydra.main(version_base="1.1", config_path="conf", config_name="config_mil")
def main(cfg: DictConfig) -> None:
    """Run a MIL experiment through the shared task-aware runner."""
    print("=" * 70)
    logger.info("BioBlobs MIL Training")
    print("=" * 70)

    hydra_cfg = HydraConfig.get()
    output_dir = hydra_cfg.runtime.output_dir
    run_baseline_experiment(cfg, output_dir)


if __name__ == "__main__":
    main()
