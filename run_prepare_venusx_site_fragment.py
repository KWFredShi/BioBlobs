"""Prepare the VenusX site-fragment dataset without starting training."""

from __future__ import annotations

import hydra
from loguru import logger
from omegaconf import DictConfig

from bioblobs.datasets.venusx_dataset import ensure_prepared_dataset


@hydra.main(version_base="1.1", config_path="conf", config_name="test_preprocessing_venusx")
def main(cfg: DictConfig) -> None:
    prepared_root = ensure_prepared_dataset(cfg)
    logger.success("Prepared VenusX dataset at {}", prepared_root)


if __name__ == "__main__":
    main()
