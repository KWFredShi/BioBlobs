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
from utils.datasets import get_dataset, create_dataloader
from utils.utils import set_seed

# Model classes
from utils.training import (
    MultiStageBioBlobsLightning,
    MultiStageBioBlobsMultiLabelLightning,
    create_wandb_logger,
    create_trainer,
    train_and_evaluate_stage,
    initialize_codebook,
)

# Checkpoint utilities
from utils.save_checkpoints import create_checkpoint_callback, save_final_summary


@hydra.main(version_base="1.1", config_path="conf", config_name="config_bioblobs_multistage")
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
        dataset_name=cfg.data.dataset_name,
        split=cfg.data.split,
        split_similarity_threshold=cfg.data.split_similarity_threshold,
        data_dir=to_absolute_path(cfg.data.data_dir),
        test_mode=cfg.data.get("test_mode", False),
        edge_types=cfg.data.edge_types,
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

    # Create multi-stage model (choose based on dataset type)
    print("\nCreating Multi-Stage BioBlobs model...")
    if cfg.data.dataset_name == "go":
        print("Using MultiStageBioBlobsMultiLabelLightning for multi-label GO classification")
        model = MultiStageBioBlobsMultiLabelLightning(cfg.model, cfg.train, num_classes)
    else:
        print("Using MultiStageBioBlobsLightning for single-label classification")
        model = MultiStageBioBlobsLightning(cfg.model, cfg.train, num_classes)

    print("\nModel Architecture:")
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(
        f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}"
    )

    # Create single WandB logger for entire multi-stage training
    wandb_logger = create_wandb_logger(cfg)
    
    # Log initial config to WandB
    if wandb_logger is not None:
        wandb_logger.experiment.config.update({
            "dataset": cfg.data.dataset_name,
            "total_epochs": cfg.train.stage0.epochs + cfg.train.stage1.epochs,
            "batch_size": cfg.train.batch_size,
            "num_classes": num_classes,
        })

    # ============================================================================
    # STAGE 0: Baseline Training (Bypass Codebook)
    # ============================================================================
    
    checkpoint_callback_stage0 = create_checkpoint_callback(custom_output_dir, stage_idx=0, cfg=cfg)
    trainer_stage0, timing_callback_stage0 = create_trainer(
        cfg, stage_idx=0, custom_output_dir=custom_output_dir, 
        wandb_logger=wandb_logger, checkpoint_callback=checkpoint_callback_stage0
    )
    
    stage0_results = train_and_evaluate_stage(
        model, trainer_stage0, train_loader, val_loader, test_loader,
        stage_idx=0, checkpoint_callback=checkpoint_callback_stage0,
        cfg=cfg, custom_output_dir=custom_output_dir, timing_callback=timing_callback_stage0
    )

    # ============================================================================
    # CODEBOOK INITIALIZATION (K-MEANS) - Before Stage 1
    # ============================================================================
    
    print("\n" + "=" * 70)
    print("CODEBOOK INITIALIZATION (K-MEANS)")
    print("=" * 70)
    print("Initializing VQ codebook from Stage 0 cluster features...")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    init_stats = initialize_codebook(
        model=model,
        train_loader=train_loader,
        device=device,
        max_batches=cfg.train.get("kmeans_max_batches", 50),
    )
    
    # Save initialization stats
    init_dir = os.path.join(custom_output_dir, "codebook_initialization")
    os.makedirs(init_dir, exist_ok=True)
    init_stats_path = os.path.join(init_dir, "initialization_stats.json")
    with open(init_stats_path, "w") as f:
        json.dump(init_stats, f, indent=2)
    
    print(f"✓ Codebook initialized: {init_stats['codebook_size']} codes, {init_stats['embedding_dim']} dims")
    print(f"✓ Initialization method: {init_stats['initialization_method']}")
    print(f"✓ Stats saved to: {init_stats_path}")
    
    # Log initialization to WandB
    if wandb_logger is not None:
        wandb_logger.experiment.log({
            "codebook/size": init_stats['codebook_size'],
            "codebook/embedding_dim": init_stats['embedding_dim'],
            "codebook/init_method": init_stats['initialization_method'],
        })

    # ============================================================================
    # STAGE 1: Joint Fine-Tuning (With Codebook)
    # ============================================================================
    
    checkpoint_callback_stage1 = create_checkpoint_callback(custom_output_dir, stage_idx=1, cfg=cfg)
    trainer_stage1, timing_callback_stage1 = create_trainer(
        cfg, stage_idx=1, custom_output_dir=custom_output_dir,
        wandb_logger=wandb_logger, checkpoint_callback=checkpoint_callback_stage1
    )
    
    stage1_results = train_and_evaluate_stage(
        model, trainer_stage1, train_loader, val_loader, test_loader,
        stage_idx=1, checkpoint_callback=checkpoint_callback_stage1,
        cfg=cfg, custom_output_dir=custom_output_dir, timing_callback=timing_callback_stage1
    )

    # ============================================================================
    # FINAL SUMMARY
    # ============================================================================
    
    save_final_summary(cfg, custom_output_dir, stage0_results, stage1_results, init_stats, wandb_logger)
    
    # Finish WandB run after both stages complete
    if wandb_logger is not None and cfg.train.use_wandb:
        wandb.finish()


if __name__ == "__main__":
    main()
