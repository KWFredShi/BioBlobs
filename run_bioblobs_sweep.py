"""
BioBlobs W&B Sweep Script

Dedicated script for hyperparameter tuning with W&B Sweeps.
Wraps the training logic from run_bioblobs_lightning.py with sweep integration.

Usage:
    1. Initialize sweep: wandb sweep conf/sweep_config.yaml
    2. Run agent: wandb agent SWEEP_ID
"""

import os
import torch
import wandb
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf
import pytorch_lightning as pl
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
from loguru import logger

# Data utilities
from bioblobs.datasets import get_dataset, create_dataloader
from bioblobs.utils import set_seed
from bioblobs.training import BioBlobsLightningModule


def train_with_config(config: dict = None):
    """
    Training function called by W&B sweep agent.
    
    Args:
        config: Hyperparameters from W&B sweep (optional, uses wandb.config if None)
    """
    # Initialize W&B run (if not already initialized by agent)
    if wandb.run is None:
        wandb.init()
    
    # Get sweep config
    sweep_config = config if config is not None else dict(wandb.config)
    
    logger.info("=" * 70)
    logger.info("BioBlobs W&B Sweep Training")
    logger.info("=" * 70)
    logger.info("Sweep parameters: {}", sweep_config)
    
    # Initialize Hydra configuration programmatically
    config_dir = os.path.join(os.getcwd(), "conf")
    with initialize_config_dir(version_base="1.1", config_dir=config_dir):
        cfg = compose(config_name="develop")
    
    # Override Hydra config with sweep parameters
    logger.info("Overriding config from sweep parameters:")
    OmegaConf.set_struct(cfg, False)  # Allow dynamic config changes
    
    # Training hyperparameters
    if 'lr' in sweep_config:
        cfg.training.lr = sweep_config['lr']
        logger.info("  - lr: {}", sweep_config['lr'])
    if 'batch_size' in sweep_config:
        cfg.training.batch_size = sweep_config['batch_size']
        logger.info("  - batch_size: {}", sweep_config['batch_size'])
    if 'epochs' in sweep_config:
        cfg.training.epochs = sweep_config['epochs']
        logger.info("  - epochs: {}", sweep_config['epochs'])
    if 'warmup_epochs' in sweep_config:
        cfg.training.warmup_epochs = sweep_config['warmup_epochs']
        logger.info("  - warmup_epochs: {}", sweep_config['warmup_epochs'])
    if 'use_cosine_schedule' in sweep_config:
        cfg.training.use_cosine_schedule = sweep_config['use_cosine_schedule']
        logger.info("  - use_cosine_schedule: {}", sweep_config['use_cosine_schedule'])
    
    # Encoder hyperparameters
    if 'num_layers' in sweep_config:
        cfg.encoders.num_layers = sweep_config['num_layers']
        logger.info("  - encoders.num_layers: {}", sweep_config['num_layers'])
    if 'encoder_drop_rate' in sweep_config:
        cfg.encoders.drop_rate = sweep_config['encoder_drop_rate']
        logger.info("  - encoders.drop_rate: {}", sweep_config['encoder_drop_rate'])
    
    # Decoder hyperparameters
    if 'decoder_drop_rate' in sweep_config:
        cfg.decoders.drop_rate = sweep_config['decoder_drop_rate']
        logger.info("  - decoders.drop_rate: {}", sweep_config['decoder_drop_rate'])
    
    # Force W&B logging for sweep
    if "wandb" not in cfg:
        cfg.wandb = {}
    cfg.wandb.use_wandb = True
    
    OmegaConf.set_struct(cfg, True)  # Re-enable struct mode
    logger.success("✓ Config overridden from sweep parameters")
    
    # Setup
    set_seed(cfg.training.seed)
    logger.info("Using device: {}", "CUDA" if torch.cuda.is_available() else "CPU")
    
    # Create output directory for this run
    output_dir = os.path.join("./outputs/sweeps", wandb.run.name)
    os.makedirs(output_dir, exist_ok=True)
    logger.info("Output directory: {}", output_dir)
    
    # Load datasets
    print("\n" + "=" * 70)
    logger.info("Loading Datasets")
    print("=" * 70)
    train_dataset, val_dataset, test_dataset, num_classes = get_dataset(cfg.datasets)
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
    logger.info("Creating BioBlobsLightningModule")
    print("=" * 70)
    lightning_module = BioBlobsLightningModule(cfg, num_classes)
    
    # Count parameters
    total_params = sum(p.numel() for p in lightning_module.parameters())
    trainable_params = sum(p.numel() for p in lightning_module.parameters() if p.requires_grad)
    logger.success("Total parameters: {:,}", total_params)
    logger.success("Trainable parameters: {:,}", trainable_params)
    
    # Log model size to W&B
    wandb.log({
        "total_params": total_params,
        "trainable_params": trainable_params,
    })
    
    # Setup WandB logger (reuse existing run)
    # Use global W&B configuration
    wandb_project = cfg.get("wandb", {}).get("project_name", "BioBlobs")
    wandb_logger = WandbLogger(
        project=wandb_project,
        name=wandb.run.name,  # Use W&B-assigned name
        config=OmegaConf.to_container(cfg, resolve=True),
        save_dir=output_dir,
        # Reuse the existing wandb run created by the agent
        experiment=wandb.run,
    )
    logger.success("WandB logger configured (project: {})", wandb_project)
    
    # Setup callbacks
    callbacks = []
    
    # Checkpoint callback (save best model)
    checkpoint_callback = ModelCheckpoint(
        dirpath=output_dir,
        filename="best-{epoch:02d}-{val_acc:.4f}",
        monitor="val_acc",
        mode="max",
        save_top_k=1,
        save_last=False,  # Don't save last for sweeps to save space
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
        accelerator="auto",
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
    logger.info("Training")
    print("=" * 70)
    trainer.fit(lightning_module, train_loader, val_loader)
    
    # Test evaluation
    print("\n" + "=" * 70)
    logger.info("Test Evaluation")
    print("=" * 70)
    test_results = trainer.test(lightning_module, test_loader)
    
    # Log final results
    best_val_acc = checkpoint_callback.best_model_score.item() if checkpoint_callback.best_model_score else 0.0
    test_loss = test_results[0]["test_loss"]
    test_acc = test_results[0]["test_acc"]
    
    logger.info("Test Results:")
    logger.info("  Test Loss: {:.4f}", test_loss)
    logger.info("  Test Acc:  {:.4f}", test_acc)
    logger.info("Best Val Acc: {:.4f}", best_val_acc)
    
    # Log summary metrics to W&B
    wandb.log({
        "best_val_acc": best_val_acc,
        "final_test_loss": test_loss,
        "final_test_acc": test_acc,
    })
    
    print("\n" + "=" * 70)
    logger.success("Training Complete!")
    print("=" * 70)
    logger.info("Best checkpoint: {}", checkpoint_callback.best_model_path)
    
    # Return metric for W&B optimization
    return best_val_acc


def main():
    """
    Main entry point for W&B sweep agent.
    """
    # Initialize W&B (agent will call this function)
    wandb.init()
    
    # Run training with sweep config
    best_val_acc = train_with_config()
    
    # Finish W&B run
    wandb.finish()


if __name__ == "__main__":
    main()
