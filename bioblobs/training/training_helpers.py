"""
Training helper functions for BioBlobs multi-stage training.

This module provides utilities for creating trainers, loggers, and orchestrating
training/evaluation stages.
"""

import os
import json
import torch
import pytorch_lightning as pl
from pytorch_lightning.loggers import WandbLogger
from datetime import datetime
from .callbacks import EpochTimingCallback
from ..analysis import run_interpretability_analysis


def create_wandb_logger(cfg):
    """Create WandB logger for the entire multi-stage training run."""
    if not cfg.train.use_wandb:
        return None
    
    timestamp = datetime.now().strftime("%Y-%m-%d")
    
    return WandbLogger(
        project=cfg.train.wandb_project,
        name=f"{cfg.data.dataset_name}_multistage_{cfg.train.job_name}_{timestamp}",
        tags=["bioblobs-multistage", cfg.data.dataset_name],
    )


def create_trainer(cfg, stage_idx, custom_output_dir, wandb_logger, checkpoint_callback):
    """Create PyTorch Lightning trainer for a specific stage.
    
    Args:
        cfg: Hydra config
        stage_idx: Current stage index (0 or 1)
        custom_output_dir: Base output directory
        wandb_logger: WandB logger instance (shared across stages)
        checkpoint_callback: Checkpoint callback for this stage
    
    Returns:
        Tuple of (trainer, timing_callback)
    """
    stage_cfg = getattr(cfg.train, f"stage{stage_idx}")
    
    # Log stage transition to WandB
    if wandb_logger is not None:
        stage_name = ["baseline", "joint_fine_tuning"][stage_idx]
        wandb_logger.experiment.config.update({
            f"stage{stage_idx}_epochs": stage_cfg.epochs,
            f"stage{stage_idx}_lr": stage_cfg.lr,
            f"stage{stage_idx}_name": stage_name,
        }, allow_val_change=True)
    
    # Create timing callback to track and log epoch timing
    stage_output_dir = os.path.join(custom_output_dir, f"stage{stage_idx}")
    timing_callback = EpochTimingCallback(stage_idx=stage_idx, output_dir=stage_output_dir)
    
    trainer = pl.Trainer(
        max_epochs=stage_cfg.epochs,
        logger=wandb_logger,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1 if torch.cuda.is_available() else None,
        log_every_n_steps=20,
        default_root_dir=stage_output_dir,
        callbacks=[checkpoint_callback, timing_callback],
        enable_checkpointing=True,
        enable_progress_bar=True,
    )
    
    return trainer, timing_callback


def train_and_evaluate_stage(
    model, trainer, train_loader, val_loader, test_loader, 
    stage_idx, checkpoint_callback, cfg, custom_output_dir, timing_callback
):
    """Train and evaluate a specific stage."""
    stage_name = ["baseline", "joint_fine_tuning"][stage_idx]
    stage_display = ["BASELINE TRAINING", "JOINT FINE-TUNING WITH CODEBOOK"][stage_idx]
    
    print("\n" + "=" * 70)
    print(f"STAGE {stage_idx}: {stage_display}")
    print("=" * 70)
    
    # Log stage transition to WandB
    if trainer.logger is not None and isinstance(trainer.logger, WandbLogger):
        trainer.logger.experiment.log({
            "stage/current": stage_idx,
            "stage/name": stage_name,
        })
    
    # Setup stage
    model.setup_stage(stage_idx=stage_idx)
    
    # Train
    stage_cfg = getattr(cfg.train, f"stage{stage_idx}")
    print(f"\n📚 Training Stage {stage_idx} for {stage_cfg.epochs} epochs...")
    trainer.fit(model, train_loader, val_loader)
    
    # Save timing data after training completes
    if timing_callback is not None:
        timing_data = timing_callback.save_timing_data()
        if timing_data:
            print(f"\n⏱️  Timing Summary for Stage {stage_idx}:")
            print(f"  Average train time: {timing_data['avg_train_time_seconds']:.4f}s")
            print(f"  Average validation time: {timing_data['avg_val_time_seconds']:.4f}s")
    
    # Test
    print("\n" + "=" * 70)
    print(f"TESTING STAGE {stage_idx}")
    print("=" * 70)
    
    test_results = trainer.test(model, test_loader)
    
    # Log test results to WandB with stage prefix
    if trainer.logger is not None and isinstance(trainer.logger, WandbLogger) and test_results:
        stage_test_metrics = {f"stage{stage_idx}/{k}": v for k, v in test_results[0].items()}
        trainer.logger.experiment.log(stage_test_metrics)
    
    # Collect results
    stage_results = {
        "stage": stage_idx,
        "name": stage_name,
        "test_metrics": test_results[0] if test_results else {},
        "best_checkpoint": checkpoint_callback.best_model_path,
        "last_checkpoint": checkpoint_callback.last_model_path,
    }
    
    # Run interpretability analysis
    print(f"\n🔍 Running interpretability analysis for Stage {stage_idx}...")
    stage_output_dir = os.path.join(custom_output_dir, f"stage{stage_idx}")
    
    if stage_idx == 0:
        # Stage 0: Interpretability not available in bypass mode
        stage_results["interpretability"] = {
            "note": "Interpretability analysis not available in bypass_codebook mode (Stage 0)",
            "cluster_statistics_available": True,
        }
    else:
        # Stage 1: Full interpretability available
        interpretability_summary = run_interpretability_analysis(
            model, test_loader, cfg, stage_output_dir
        )
        stage_results["interpretability"] = interpretability_summary
    
    # Save stage results
    stage_results_path = os.path.join(stage_output_dir, f"stage{stage_idx}_results.json")
    with open(stage_results_path, "w") as f:
        json.dump(stage_results, f, indent=2)
    
    # Print summary
    print(f"\n✓ Stage {stage_idx} results saved to: {stage_results_path}")
    
    # Print appropriate metric based on dataset type
    if 'test_acc' in stage_results['test_metrics']:
        print(f"✓ Stage {stage_idx} test accuracy: {stage_results['test_metrics'].get('test_acc', 'N/A'):.4f}")
    elif 'test_fmax' in stage_results['test_metrics']:
        print(f"✓ Stage {stage_idx} test F-max: {stage_results['test_metrics'].get('test_fmax', 'N/A'):.4f}")
    
    if stage_idx == 1:
        interpretability_summary = stage_results.get("interpretability", {})
        if interpretability_summary and interpretability_summary.get("enabled"):
            print("✓ Interpretability analysis completed")
            print(f"  - Results saved to: {interpretability_summary.get('results_path', 'N/A')}")
    
    return stage_results


def initialize_codebook(model, train_loader, device, max_batches=50):
    """Initialize codebook from training data using K-means clustering.
    
    Args:
        model: MultiStageBioBlobsLightning model with codebook
        train_loader: Training data loader
        device: Device to run on
        max_batches: Maximum number of batches to use for initialization
        
    Returns:
        Dictionary with initialization statistics
    """
    print(f"Initializing codebook with K-means (max_batches={max_batches})")
    
    # Move model to device
    model.to(device)
    
    # Call the model's codebook initialization method
    model.model.kmeans_init_from_loader(
        loader=train_loader,
        max_batches=max_batches,
        device=device
    )
    
    # Return initialization stats
    stats = {
        "codebook_size": model.model.codebook.K,
        "embedding_dim": model.model.codebook.D,
        "initialization_method": "kmeans_from_clusters",
        "max_batches_used": max_batches,
    }
    
    print(f"✓ Codebook initialized: {stats['codebook_size']} codes, {stats['embedding_dim']} dims")
    
    return stats
