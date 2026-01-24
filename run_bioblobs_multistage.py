"""
BioBlobs Multi-Stage Training Script
Stage 0: Train baseline model (bypass codebook)
Stage 1: Fine-tune with codebook enabled
"""

import os
import json
import hydra
from omegaconf import DictConfig, OmegaConf
import torch
import wandb
from hydra.utils import to_absolute_path

# Data utilities
from bioblobs.datasets import get_dataset, create_dataloader
from bioblobs.utils import set_seed


# Checkpoint utilities
from bioblobs.save_checkpoints import create_checkpoint_callback, save_final_summary


@hydra.main(version_base="1.1", config_path="conf", config_name="develop")
def main(cfg: DictConfig):
    print("BioBlobs Multi-Stage Training")
    print("=" * 70)
    print(OmegaConf.to_yaml(cfg))

    set_seed(cfg.train.seed)

    from hydra.core.hydra_config import HydraConfig

    hydra_cfg = HydraConfig.get()
    custom_output_dir = hydra_cfg.runtime.output_dir

    print(f"Output directory: {custom_output_dir}")

    # Get datasets
    train_dataset, val_dataset, test_dataset, num_classes = get_dataset(
        cfg.datasets
    )

    # Create dataloaders
    train_loader = create_dataloader(
        train_dataset, cfg.train.batch_size, cfg.train.num_workers, shuffle=True
    )
    val_loader = create_dataloader(
        val_dataset, cfg.train.batch_size, cfg.train.num_workers, shuffle=False
    )
    test_loader = create_dataloader(
        test_dataset, cfg.train.batch_size, cfg.train.num_workers, shuffle=False
    )


    return



if __name__ == "__main__":
    main()
