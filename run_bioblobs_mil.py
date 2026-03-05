"""
BioBlobs MIL Training Script

Tests BioBlobsFramework with Multiple Instance Learning:
- GVP encoder
- DiffPool partitioner (learned soft clusters → blobs)
- MIL decoder (attention-based pooling + classification)

Training on EC dataset with PyTorch Lightning automation.
"""

import torch
import hydra
from omegaconf import DictConfig, OmegaConf
import pytorch_lightning as pl
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
from loguru import logger

# Data utilities
from bioblobs.datasets import get_dataset, create_dataloader
from bioblobs.utils import set_seed
from bioblobs.training import BioBlobsLightningModule


@hydra.main(version_base="1.1", config_path="conf", config_name="config_mil")
def main(cfg: DictConfig):
    """Main training function for MIL experiments."""

    print("=" * 70)
    logger.info("BioBlobs MIL Training")
    print("=" * 70)
    logger.info("Configuration:\n{}", OmegaConf.to_yaml(cfg))

    # Setup
    set_seed(cfg.training.seed)
    logger.info("Using device: {}", "CUDA" if torch.cuda.is_available() else "CPU")

    # Get Hydra output directory
    from hydra.core.hydra_config import HydraConfig
    hydra_cfg = HydraConfig.get()
    output_dir = hydra_cfg.runtime.output_dir
    logger.info("Output directory: {}", output_dir)

    # Load datasets
    print("\n" + "=" * 70)
    logger.info("Loading Datasets")
    print("=" * 70)
    train_dataset, val_dataset, test_dataset, num_classes = get_dataset(cfg)
    logger.success("Train: {} samples", len(train_dataset))
    logger.success("Val: {} samples", len(val_dataset))
    logger.success("Test: {} samples", len(test_dataset))
    logger.success("Num classes: {}", num_classes)

    # Create dataloaders
    train_loader = create_dataloader(
        train_dataset, cfg.training.batch_size, cfg.training.num_workers, shuffle=True
    )
    val_loader = create_dataloader(
        val_dataset, cfg.training.batch_size, cfg.training.num_workers, shuffle=False
    )
    test_loader = create_dataloader(
        test_dataset, cfg.training.batch_size, cfg.training.num_workers, shuffle=False
    )

    # Create Lightning module
    print("\n" + "=" * 70)
    logger.info("Creating BioBlobsLightningModule with MIL")
    print("=" * 70)
    lightning_module = BioBlobsLightningModule(cfg, num_classes)
    
    # Count parameters
    total_params = sum(p.numel() for p in lightning_module.parameters())
    trainable_params = sum(p.numel() for p in lightning_module.parameters() if p.requires_grad)
    logger.success("Total parameters: {:,}", total_params)
    logger.success("Trainable parameters: {:,}", trainable_params)
    
    # Log MIL-specific info
    if hasattr(lightning_module.model.decoder, 'mil_head'):
        logger.info("MIL Decoder Configuration:")
        logger.info("  - Embedding dim: {}", lightning_module.model.decoder.embedding_dim)
        logger.info("  - Return attention: {}", lightning_module.model.decoder.return_attention)
        logger.info("  - Max clusters: {}", lightning_module.model.decoder.max_clusters or "auto-detect")

    # Setup WandB logger (optional)
    use_wandb = cfg.get("wandb", {}).get("use_wandb", cfg.training.get("use_wandb", False))
    wandb_logger = None
    if use_wandb:
        # Use global W&B configuration
        wandb_project = cfg.get("wandb", {}).get("project_name", "BioBlobs")
        wandb_job_name = cfg.get("wandb", {}).get("job_name", "mil_experiment")
        
        # Create descriptive run name
        run_name = f"{wandb_job_name}_{cfg.datasets.dataset_name}_level{cfg.datasets.ec_level}_MIL"
        
        wandb_logger = WandbLogger(
            project=wandb_project,
            name=run_name,
            config=OmegaConf.to_container(cfg, resolve=True),
            save_dir=output_dir,
        )
        logger.success("WandB logger initialized (project: {}, name: {})", wandb_project, run_name)
    else:
        logger.info("WandB disabled")

    # Setup callbacks
    callbacks = []
    
    # Checkpoint callback (save best model)
    checkpoint_callback = ModelCheckpoint(
        dirpath=output_dir,
        filename="best-{epoch:02d}-{val_acc:.4f}",
        monitor="val_acc",
        mode="max",
        save_top_k=1,
        save_last=True,
    )
    callbacks.append(checkpoint_callback)
    logger.success("Checkpoint callback configured (monitor: val_acc)")
    
    # Learning rate monitor
    if cfg.training.get("use_cosine_schedule", False):
        lr_monitor = LearningRateMonitor(logging_interval='epoch')
        callbacks.append(lr_monitor)
        logger.success("LR monitor callback added")

    # Create Lightning Trainer
    print("\n" + "=" * 70)
    logger.info("Creating PyTorch Lightning Trainer")
    print("=" * 70)
    trainer = pl.Trainer(
        max_epochs=cfg.training.epochs,
        logger=wandb_logger,
        callbacks=callbacks,
        accelerator="auto",  # Automatically select GPU/CPU
        devices=1,
        log_every_n_steps=10,
        deterministic=True,
        enable_progress_bar=True,
        default_root_dir=output_dir,
    )
    logger.success("Trainer configured:")
    logger.success("  - Max epochs: {}", cfg.training.epochs)
    logger.success("  - Accelerator: auto")
    logger.success("  - Deterministic: True")
    logger.success("  - Logs directory: {}", output_dir)

    # Training
    print("\n" + "=" * 70)
    logger.info("Training MIL Model")
    print("=" * 70)
    trainer.fit(lightning_module, train_loader, val_loader)

    # Test evaluation
    print("\n" + "=" * 70)
    logger.info("Test Evaluation")
    print("=" * 70)
    test_results = trainer.test(lightning_module, test_loader)

    logger.info("Test Results:")
    logger.info("  Test Loss: {:.4f}", test_results[0]["test_loss"])
    logger.info("  Test Acc:  {:.4f}", test_results[0]["test_acc"])
    logger.info("Best Val Acc: {:.4f}", checkpoint_callback.best_model_score)

    # MIL-specific analysis
    print("\n" + "=" * 70)
    logger.info("MIL Analysis")
    print("=" * 70)
    logger.info("Attention weights are logged during validation/test.")
    logger.info("Use wandb or check outputs for blob importance rankings.")

    print("\n" + "=" * 70)
    logger.success("MIL Training Complete!")
    print("=" * 70)
    logger.info("Best checkpoint: {}", checkpoint_callback.best_model_path)
    logger.info("Attention weights saved in model outputs (if return_attention=true)")


if __name__ == "__main__":
    main()
