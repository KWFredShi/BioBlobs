# PyTorch Lightning Migration Guide

## Overview

This document explains the migration from manual training loops to PyTorch Lightning for BioBlobs.

## Files

- **`run_bioblobs.py`**: Original script with manual training loop
- **`run_bioblobs_lightning.py`**: New script using PyTorch Lightning
- **`bioblobs/training/train.py`**: Contains both manual functions and `BioBlobsLightningModule`

## Key Differences

### 1. Training Loop

**Before (Manual)**:
```python
for epoch in range(cfg.training.epochs):
    train_loss, train_acc = train_epoch(framework, train_loader, optimizer, device)
    val_loss, val_acc = evaluate(framework, val_loader, device)
    if scheduler is not None:
        scheduler.step()
    # Manual logging and checkpointing
```

**After (Lightning)**:
```python
trainer = pl.Trainer(max_epochs=cfg.training.epochs, ...)
trainer.fit(lightning_module, train_loader, val_loader)
```

### 2. Device Management

**Before**: Manual device handling
```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
framework = framework.to(device)
batch = batch.to(device)
```

**After**: Automatic
```python
trainer = pl.Trainer(accelerator="auto", devices=1)
# Lightning handles all device management
```

### 3. Checkpointing

**Before**: Manual implementation needed
```python
if val_acc > best_val_acc:
    best_val_acc = val_acc
    torch.save(framework.state_dict(), 'best_model.pt')
```

**After**: Built-in callback
```python
checkpoint_callback = ModelCheckpoint(
    monitor="val_acc",
    mode="max",
    save_top_k=1,
)
```

### 4. Logging

**Before**: Manual WandB calls
```python
wandb.init(project="...", ...)
wandb.log({"train_loss": train_loss, ...})
```

**After**: Built-in logger
```python
wandb_logger = WandbLogger(project="...", ...)
trainer = pl.Trainer(logger=wandb_logger)
# Logging handled automatically in training_step
```

### 5. Optimizer/Scheduler

**Before**: Manual setup in main script
```python
optimizer = torch.optim.Adam(framework.parameters(), lr=lr)
scheduler = get_cosine_schedule_with_warmup(optimizer, ...)
# Manual scheduler.step() in training loop
```

**After**: Configured in module
```python
class BioBlobsLightningModule(pl.LightningModule):
    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        scheduler = get_cosine_schedule_with_warmup(optimizer, ...)
        return {'optimizer': optimizer, 'lr_scheduler': scheduler}
```

## Usage

### Running the Original Script
```bash
python run_bioblobs.py
```

### Running the Lightning Script
```bash
python run_bioblobs_lightning.py
```

Both use the same config file (`conf/develop.yaml`) and produce similar results.

## Benefits of Lightning Version

1. **Less Boilerplate**: ~80 lines vs ~150 lines in training loop
2. **Automatic Features**: 
   - Device management (CPU/GPU)
   - Progress bars
   - Gradient accumulation
   - Mixed precision training (16-bit)
   - Distributed training
3. **Better Checkpointing**: Automatic saving of best models
4. **Cleaner Code**: Training logic separated into `BioBlobsLightningModule`
5. **Extensibility**: Easy to add callbacks for custom behavior

## Configuration Compatibility

The Lightning module works with all existing configs:
- ✅ `conf/develop.yaml` (baseline without partitioner)
- ✅ `conf/config_bioblobs.yaml` (with partitioner)
- ✅ Any future configs (automatically adapts based on `enabled` flags)

## Multi-GPU Training

To use multiple GPUs, simply change the trainer config:

```python
trainer = pl.Trainer(
    max_epochs=cfg.training.epochs,
    accelerator="gpu",
    devices=4,  # Use 4 GPUs
    strategy="ddp",  # Distributed Data Parallel
)
```

No other code changes needed!

## Testing

Both scripts produce identical results when run with the same config and seed:

```bash
# Test baseline
python run_bioblobs.py training.seed=42
python run_bioblobs_lightning.py training.seed=42
# Results should match
```
