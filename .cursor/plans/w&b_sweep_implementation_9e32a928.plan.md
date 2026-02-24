---
name: W&B Sweep Implementation
overview: Implement W&B Sweep hyperparameter tuning for BioBlobs Lightning training using a separate sweep script, keeping run_bioblobs_lightning.py unchanged.
todos:
  - id: "1"
    content: Create run_bioblobs_sweep.py - dedicated sweep script with W&B integration
    status: pending
  - id: "2"
    content: Create conf/sweep_config.yaml with example W&B sweep configuration for common hyperparameters
    status: pending
  - id: "3"
    content: Create docs/wandb_sweep_guide.md with step-by-step usage instructions
    status: pending
isProject: false
---

# W&B Sweep Implementation Plan (Updated)

## Overview

Create a **separate sweep script** (`run_bioblobs_sweep.py`) for W&B hyperparameter tuning, keeping the original `run_bioblobs_lightning.py` unchanged. This approach provides cleaner separation of concerns and avoids modifying production training code.

## Architecture

The implementation follows this flow:

```
W&B Sweep Config → wandb sweep → wandb agent → run_bioblobs_sweep.py → Override Hydra cfg → Training
```

Key design:

- `run_bioblobs_lightning.py` remains unchanged (production training)
- `run_bioblobs_sweep.py` wraps the training function with W&B sweep logic
- Sweep parameters from W&B override Hydra config values dynamically

## Implementation Steps

### 1. Create `run_bioblobs_sweep.py` (NEW)

**Location**: `/home/wangx86/ongoing/BioBlobs/run_bioblobs_sweep.py`

**Purpose**: Dedicated sweep script that integrates W&B with Hydra configuration

**Key features**:

- Imports and reuses components from `run_bioblobs_lightning.py`
- Wraps training logic in a function that W&B can call
- Reads sweep parameters from `wandb.config`
- Overrides Hydra config values before model initialization
- Logs metrics back to W&B for sweep optimization

**Advantages over modifying original script**:

- No risk of breaking existing training workflows
- Clear separation: production vs. hyperparameter tuning
- Easier to maintain and test
- Can have sweep-specific optimizations (e.g., shorter runs, different logging)

**Advantages over modifying original script**:

- No risk of breaking existing training workflows
- Clear separation: production vs. hyperparameter tuning
- Easier to maintain and test
- Can have sweep-specific optimizations (e.g., shorter runs, different logging)

### 2. Create Sweep Configuration File

**Location**: `/home/wangx86/ongoing/BioBlobs/conf/sweep_config.yaml` (new file)

**Purpose**: Define W&B sweep search space and strategy

**Structure**:

- `program`: Path to sweep script (`run_bioblobs_sweep.py`)
- `method`: Search strategy (grid, random, bayes)
- `metric`: Objective metric (e.g., `val_acc`)
- `parameters`: Search space for hyperparameters
  - Training: `lr`, `batch_size`, `epochs`, `warmup_epochs`
  - Encoder: `num_layers`, `encoder_drop_rate`
  - Decoder: `decoder_drop_rate`
  - Optional: Partitioner and codebook params if enabled

**Example structure**:

```yaml
program: run_bioblobs_sweep.py
method: bayes
metric:
  name: val_acc
  goal: maximize
parameters:
  lr:
    distribution: log_uniform_values
    min: 1e-5
    max: 1e-2
  batch_size:
    values: [32, 64, 128, 256]
  epochs:
    value: 30  # Fixed for sweep runs
  # ... more parameters
```

### 3. Create Usage Guide Documentation

**Location**: `/home/wangx86/ongoing/BioBlobs/docs/wandb_sweep_guide.md` (new file)

**Content**:

- Prerequisites (W&B account setup, installation)
- Step-by-step usage instructions
- How to create and customize sweep configs
- How to launch sweeps (single agent, multiple agents)
- How to monitor and analyze results
- Common patterns and best practices
- Troubleshooting tips
- Differences between `run_bioblobs_lightning.py` (production) and `run_bioblobs_sweep.py` (tuning)

## Design Decisions

### Separate Script Approach

**Why a separate script?**

1. **Safety**: Original training script remains untouched
2. **Clarity**: Clear distinction between production and experimentation
3. **Flexibility**: Can customize sweep behavior without affecting normal training
4. **Maintainability**: Easier to understand and modify each script's purpose

### Sweep Parameter Naming Convention

- Use flat parameter names in sweep config (e.g., `lr`, `batch_size`)
- Map to nested Hydra paths in code (e.g., `cfg.training.lr`)
- This keeps sweep configs simple while maintaining Hydra structure

### Config Override Strategy

- Load default Hydra config first
- Override with W&B sweep parameters
- Use `OmegaConf.set_struct(False)` to allow dynamic overrides
- Preserve all non-swept parameters from Hydra config
- Force W&B logging in sweep mode

### Integration with Hydra

The sweep script uses Hydra's programmatic API:

```python
from hydra import compose, initialize_config_dir
# Load config programmatically without @hydra.main decorator
# Override values from wandb.config
```

## Testing Considerations

1. **Normal Run**: Verify `run_bioblobs_lightning.py` still works unchanged
2. **Sweep Run**: Test `run_bioblobs_sweep.py` with simple sweep config (2-3 parameters)
3. **Config Override**: Verify sweep values correctly override Hydra config
4. **W&B Logging**: Ensure metrics and configs logged correctly in sweep

## Files to Create

1. **Create**: `run_bioblobs_sweep.py` - Dedicated sweep script
2. **Create**: `conf/sweep_config.yaml` - Example W&B sweep configuration
3. **Create**: `docs/wandb_sweep_guide.md` - Step-by-step usage guide

## Implementation Summary

- **New script**: `run_bioblobs_sweep.py` (~150-200 lines)
- **New files**: 2 additional (sweep config + usage guide)
- **No changes to**: `run_bioblobs_lightning.py`, Lightning module, framework, or other training code
- **Clean separation**: Production training vs. hyperparameter tuning