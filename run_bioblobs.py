"""
BioBlobs Baseline Training Script

Tests BioBlobsFramework with a simple baseline configuration:
- GVP encoder
- Mean pooling (no partitioner/codebook)
- MLP decoder

Training on EC dataset (level1, test_mode=true) with accuracy metrics.
"""

import math
import torch
import hydra
from omegaconf import DictConfig, OmegaConf
import wandb
from tqdm import tqdm

# Data utilities
from bioblobs.datasets import get_dataset, create_dataloader
from bioblobs.utils import set_seed
from bioblobs_framework import BioBlobsFramework


def get_cosine_schedule_with_warmup(optimizer, warmup_epochs, max_epochs):
    """Cosine learning rate schedule with warmup."""
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return max(1e-06, epoch / max(1, warmup_epochs))
        progress = (epoch - warmup_epochs) / max(1, max_epochs - warmup_epochs)
        return 0.5 * (1.0 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train_epoch(framework, dataloader, optimizer, device):
    """
    Train framework for one epoch.
    
    Args:
        framework: BioBlobsFramework instance
        dataloader: Training dataloader
        optimizer: Optimizer
        device: Device (CPU or CUDA)
        
    Returns:
        avg_loss: Average loss over the epoch
        avg_acc: Average accuracy over the epoch
    """
    framework.train()
    
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    
    progress_bar = tqdm(dataloader, desc="Training")
    
    for batch in progress_bar:
        batch = batch.to(device)
        
        # Forward pass
        logits, extra = framework(batch)
        
        # Compute loss
        loss = framework.compute_cross_entropy_loss(logits, batch.y)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # Statistics
        batch_size = batch.y.size(0)
        total_loss += loss.item() * batch_size
        
        pred = torch.argmax(logits, dim=1)
        total_correct += (pred == batch.y).sum().item()
        total_samples += batch_size
        
        # Update progress bar
        current_acc = total_correct / total_samples
        progress_bar.set_postfix({
            'loss': f'{total_loss/total_samples:.4f}',
            'acc': f'{current_acc:.4f}'
        })
    
    avg_loss = total_loss / total_samples
    avg_acc = total_correct / total_samples
    
    return avg_loss, avg_acc


def evaluate(framework, dataloader, device):
    """
    Evaluate framework on validation or test set.
    
    Args:
        framework: BioBlobsFramework instance
        dataloader: Validation/test dataloader
        device: Device (CPU or CUDA)
        
    Returns:
        avg_loss: Average loss
        avg_acc: Average accuracy
    """
    framework.eval()
    
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    
    progress_bar = tqdm(dataloader, desc="Evaluating")
    
    with torch.no_grad():
        for batch in progress_bar:
            batch = batch.to(device)
            
            # Forward pass
            logits, extra = framework(batch)
            
            # Compute loss
            loss = framework.compute_cross_entropy_loss(logits, batch.y)
            
            # Statistics
            batch_size = batch.y.size(0)
            total_loss += loss.item() * batch_size
            
            pred = torch.argmax(logits, dim=1)
            total_correct += (pred == batch.y).sum().item()
            total_samples += batch_size
            
            # Update progress bar
            current_acc = total_correct / total_samples
            progress_bar.set_postfix({
                'loss': f'{total_loss/total_samples:.4f}',
                'acc': f'{current_acc:.4f}'
            })
    
    avg_loss = total_loss / total_samples
    avg_acc = total_correct / total_samples
    
    return avg_loss, avg_acc


@hydra.main(version_base="1.1", config_path="conf", config_name="develop")
def main(cfg: DictConfig):
    """Main training function."""
    
    print("=" * 70)
    print("BioBlobs Baseline Training")
    print("=" * 70)
    print("\nConfiguration:")
    print(OmegaConf.to_yaml(cfg))
    
    # Setup
    set_seed(cfg.training.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nUsing device: {device}")
    
    # Get Hydra output directory
    from hydra.core.hydra_config import HydraConfig
    hydra_cfg = HydraConfig.get()
    output_dir = hydra_cfg.runtime.output_dir
    print(f"Output directory: {output_dir}")
    
    # Load datasets
    print("\n" + "=" * 70)
    print("Loading Datasets")
    print("=" * 70)
    train_dataset, val_dataset, test_dataset, num_classes = get_dataset(cfg.datasets)
    print(f"✓ Train: {len(train_dataset)} samples")
    print(f"✓ Val: {len(val_dataset)} samples")
    print(f"✓ Test: {len(test_dataset)} samples")
    print(f"✓ Num classes: {num_classes}")
    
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
    
    # Create framework
    print("\n" + "=" * 70)
    print("Creating BioBlobsFramework")
    print("=" * 70)
    framework = BioBlobsFramework(cfg, num_classes)
    framework = framework.to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in framework.parameters())
    trainable_params = sum(p.numel() for p in framework.parameters() if p.requires_grad)
    print(f"\n✓ Total parameters: {total_params:,}")
    print(f"✓ Trainable parameters: {trainable_params:,}")
    
    # Setup optimizer
    lr = cfg.training.get('lr', 1e-3)  # Default to 1e-3 if not in config
    optimizer = torch.optim.Adam(framework.parameters(), lr=lr)
    print(f"\n✓ Optimizer: Adam (lr={lr})")
    
    # Setup learning rate scheduler (if enabled)
    scheduler = None
    if cfg.training.get('use_cosine_schedule', False):
        warmup_epochs = cfg.training.get('warmup_epochs', 0)
        scheduler = get_cosine_schedule_with_warmup(
            optimizer, warmup_epochs=warmup_epochs, max_epochs=cfg.training.epochs
        )
        print(f"✓ LR Scheduler: Cosine with warmup (warmup_epochs={warmup_epochs})")
    
    # Initialize WandB
    use_wandb = cfg.training.get('use_wandb', True)
    if use_wandb:
        wandb_project = cfg.training.get('wandb_project', 'bioblobs-baseline')
        wandb.init(
            project=wandb_project,
            name=f"baseline_{cfg.datasets.dataset_name}_level{cfg.datasets.ec_level}",
            config=OmegaConf.to_container(cfg, resolve=True),
            tags=['baseline', 'gvp', 'pooling', cfg.datasets.dataset_name]
        )
        print(f"✓ WandB initialized (project: {wandb_project})")
    else:
        print("✓ WandB disabled")
    
    # Training loop
    print("\n" + "=" * 70)
    print("Training")
    print("=" * 70)
    
    best_val_acc = 0.0
    
    for epoch in range(cfg.training.epochs):
        print(f"\nEpoch {epoch + 1}/{cfg.training.epochs}")
        print("-" * 70)
        
        # Train
        train_loss, train_acc = train_epoch(framework, train_loader, optimizer, device)
        
        # Validate
        val_loss, val_acc = evaluate(framework, val_loader, device)
        
        # Update scheduler
        if scheduler is not None:
            scheduler.step()
            current_lr = optimizer.param_groups[0]['lr']
        else:
            current_lr = lr
        
        # Print results
        print(f"\nEpoch {epoch + 1} Results:")
        print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
        print(f"  Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.4f}")
        print(f"  LR: {current_lr:.6f}")
        
        # Track best validation accuracy
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            print(f"  ✓ New best validation accuracy: {best_val_acc:.4f}")
        
        # Log to WandB
        if use_wandb:
            wandb.log({
                'epoch': epoch + 1,
                'train_loss': train_loss,
                'train_acc': train_acc,
                'val_loss': val_loss,
                'val_acc': val_acc,
                'lr': current_lr,
                'best_val_acc': best_val_acc
            })
    
    # Test evaluation
    print("\n" + "=" * 70)
    print("Test Evaluation")
    print("=" * 70)
    
    test_loss, test_acc = evaluate(framework, test_loader, device)
    
    print("\nTest Results:")
    print(f"  Test Loss: {test_loss:.4f}")
    print(f"  Test Acc:  {test_acc:.4f}")
    print(f"\nBest Val Acc: {best_val_acc:.4f}")
    
    # Log final test results to WandB
    if use_wandb:
        wandb.log({
            'test_loss': test_loss,
            'test_acc': test_acc,
            'final_best_val_acc': best_val_acc
        })
        wandb.finish()
    
    print("\n" + "=" * 70)
    print("Training Complete!")
    print("=" * 70)
    
    return framework


if __name__ == "__main__":
    main()
