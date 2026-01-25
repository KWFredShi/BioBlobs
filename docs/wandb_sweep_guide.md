# W&B Sweep Guide for BioBlobs

Complete guide for hyperparameter tuning with Weights & Biases (W&B) Sweeps on the BioBlobs framework.

## Quick Start

```bash
# 1. Login to W&B
wandb login

# 2. Initialize sweep
wandb sweep conf/sweep_config.yaml

# 3. Run agent (use the SWEEP_ID from step 2)
wandb agent YOUR_USERNAME/PROJECT_NAME/SWEEP_ID
```

## Table of Contents

1. [Overview](#overview)
2. [Prerequisites](#prerequisites)
3. [Understanding the Setup](#understanding-the-setup)
4. [Step-by-Step Usage](#step-by-step-usage)
5. [Customizing Sweep Parameters](#customizing-sweep-parameters)
6. [Running Multiple Agents](#running-multiple-agents)
7. [Monitoring Results](#monitoring-results)
8. [Best Practices](#best-practices)
9. [Troubleshooting](#troubleshooting)

## Overview

This guide covers the **dedicated sweep script approach** for BioBlobs:

- **Production training**: Use `run_bioblobs_lightning.py` (unchanged)
- **Hyperparameter tuning**: Use `run_bioblobs_sweep.py` (dedicated for sweeps)

This separation keeps production code clean while enabling powerful hyperparameter optimization.

## Prerequisites

### 1. W&B Account

Sign up at [wandb.ai](https://wandb.ai) (free for academics)

### 2. W&B Login

Authenticate once:

```bash
wandb login
```

Paste your API key from [wandb.ai/authorize](https://wandb.ai/authorize)

### 3. Verify Installation

W&B is already in your `requirements.txt`:

```bash
python -c "import wandb; print(wandb.__version__)"
```

## Understanding the Setup

### Two Scripts, Two Purposes

| Script | Purpose | When to Use |
|--------|---------|-------------|
| `run_bioblobs_lightning.py` | Production training with known hyperparameters | Normal experiments, final runs |
| `run_bioblobs_sweep.py` | Hyperparameter tuning with W&B Sweeps | Finding optimal hyperparameters |

### How It Works

```mermaid
graph LR
    SweepConfig[sweep_config.yaml] --> WandbSweep[wandb sweep]
    WandbSweep --> SweepID[Sweep ID]
    SweepID --> Agent[wandb agent]
    Agent --> RunSweep[run_bioblobs_sweep.py]
    RunSweep --> Train[Training Loop]
    Train --> Metrics[Metrics]
    Metrics --> Agent
```

1. **Define search space**: Edit `conf/sweep_config.yaml`
2. **Initialize sweep**: `wandb sweep` creates a sweep on W&B servers
3. **Run agents**: `wandb agent` pulls configs, runs training, reports metrics
4. **Optimize**: W&B uses Bayesian optimization to suggest next configs

## Step-by-Step Usage

### Step 1: Review Sweep Configuration

Check `conf/sweep_config.yaml`:

```yaml
program: run_bioblobs_sweep.py  # The sweep script
method: bayes                    # Bayesian optimization
metric:
  name: val_acc                  # Optimize validation accuracy
  goal: maximize
run_cap: 50                      # Max 50 runs
```

**Key parameters being swept** (default config):
- Learning rate: `1e-5` to `1e-2` (log scale)
- Batch size: `[32, 64, 128, 256]`
- Number of layers: `[2, 3, 4]`
- Dropout rates: `0.0` to `0.3`
- Learning rate schedule: with/without cosine schedule

### Step 2: Initialize the Sweep

From your project root:

```bash
wandb sweep conf/sweep_config.yaml
```

**Expected output:**

```
wandb: Creating sweep from: conf/sweep_config.yaml
wandb: Created sweep with ID: abc123xyz
wandb: View sweep at: https://wandb.ai/username/bioblobs-baseline/sweeps/abc123xyz
wandb: Run sweep agent with: wandb agent username/bioblobs-baseline/abc123xyz
```

**Important**: Copy the sweep ID (`username/bioblobs-baseline/abc123xyz`)!

### Step 3: Start a Sweep Agent

Run the command provided:

```bash
wandb agent username/bioblobs-baseline/abc123xyz
```

The agent will:
1. Request hyperparameter configuration from W&B
2. Run `run_bioblobs_sweep.py` with those parameters
3. Log training metrics to W&B
4. Report final `val_acc` for optimization
5. Repeat until sweep is complete or you stop it

**To stop an agent**: Press `Ctrl+C` (stops gracefully after current run)

### Step 4: Monitor Progress

Open the sweep URL in your browser:

```
https://wandb.ai/username/bioblobs-baseline/sweeps/abc123xyz
```

You'll see:
- **Parallel coordinates plot**: Visualize parameter interactions
- **Parameter importance**: Which hyperparameters matter most
- **Best runs table**: Top configurations ranked by `val_acc`
- **Live metrics**: Real-time training progress

## Customizing Sweep Parameters

### Basic Parameter Types

#### 1. Fixed Value

Use for parameters you don't want to sweep:

```yaml
epochs:
  value: 30
```

#### 2. Discrete Choices

```yaml
batch_size:
  values: [32, 64, 128, 256]
```

#### 3. Continuous Range (Uniform)

```yaml
encoder_drop_rate:
  distribution: uniform
  min: 0.0
  max: 0.3
```

#### 4. Log Scale (for learning rates)

```yaml
lr:
  distribution: log_uniform_values
  min: 1e-5
  max: 1e-2
```

### Search Methods

Edit `method` in `conf/sweep_config.yaml`:

#### Bayesian Optimization (Recommended)

```yaml
method: bayes
```

- **Best for**: Most cases (efficient, adaptive)
- **Pros**: Learns from previous runs, efficient
- **Cons**: Sequential (runs one at a time per agent)

#### Random Search

```yaml
method: random
```

- **Best for**: Initial exploration, parallel execution
- **Pros**: Simple, parallelizes well
- **Cons**: Less efficient than Bayesian

#### Grid Search

```yaml
method: grid
```

- **Best for**: Small search spaces, exhaustive search
- **Pros**: Guaranteed to try all combinations
- **Cons**: Expensive with many parameters

### Adding New Parameters to Sweep

**Example**: Add node hidden dimension to sweep

1. **Edit `conf/sweep_config.yaml`**:

```yaml
parameters:
  # ... existing parameters ...
  
  node_h_dim_scalar:
    values: [50, 100, 150, 200]
```

2. **Edit `run_bioblobs_sweep.py`** (around line 70):

```python
# Add after other encoder hyperparameters
if 'node_h_dim_scalar' in sweep_config:
    cfg.encoders.node_h_dim = [sweep_config['node_h_dim_scalar'], 16]
    logger.info("  - encoders.node_h_dim: {}", cfg.encoders.node_h_dim)
```

### Early Termination (Save Compute!)

Stop poorly performing runs early:

```yaml
early_terminate:
  type: hyperband
  min_iter: 3  # Minimum epochs before termination
  eta: 2       # Aggressiveness (higher = more aggressive)
```

**How it works**: If a run is significantly worse than the best run after epoch 3, it gets terminated.

### Limiting Total Runs

```yaml
run_cap: 50  # Stop sweep after 50 runs
```

Remove this line to run indefinitely (until manually stopped).

## Running Multiple Agents

Speed up sweeps by running multiple agents in parallel!

### Option 1: Multiple Terminal Windows

Open 3-4 terminals and run in each:

```bash
wandb agent username/bioblobs-baseline/abc123xyz
```

### Option 2: Background Processes (Linux/Mac)

```bash
# Start 4 agents in the background
for i in {1..4}; do
    wandb agent username/bioblobs-baseline/abc123xyz > sweep_agent_$i.log 2>&1 &
done

# Check running agents
jobs

# View logs
tail -f sweep_agent_1.log

# Stop all agents
killall wandb
```

### Option 3: SLURM Cluster

Create `sweep_agent.sh`:

```bash
#!/bin/bash
#SBATCH --job-name=bioblobs-sweep
#SBATCH --array=1-10           # 10 parallel agents
#SBATCH --time=4:00:00
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --output=logs/sweep_%A_%a.out

# Activate environment
source activate bioblobs

# Run agent
wandb agent username/bioblobs-baseline/abc123xyz
```

Submit:

```bash
sbatch sweep_agent.sh
```

## Monitoring Results

### During Sweep

**W&B Dashboard** shows:

1. **Parallel Coordinates Plot**
   - Visualize how parameters affect performance
   - Hover over lines to see specific configurations

2. **Parameter Importance**
   - Which hyperparameters matter most
   - Based on correlation with performance

3. **Best Runs Table**
   - Top configurations ranked by `val_acc`
   - Click to see detailed run page

4. **Live Metrics**
   - Training/validation loss and accuracy
   - Learning rate schedules

### After Sweep

**Get best configuration**:

```bash
# View best run summary
wandb sweep username/bioblobs-baseline/abc123xyz --best-run
```

**Reproduce best run** (using regular training script):

```bash
python run_bioblobs_lightning.py \
    training.lr=0.001 \
    training.batch_size=128 \
    encoders.num_layers=3 \
    encoders.drop_rate=0.15 \
    decoders.drop_rate=0.10 \
    training.use_cosine_schedule=true \
    training.warmup_epochs=5
```

**Export results**:

Download sweep data as CSV from the W&B UI for further analysis.

## Best Practices

### 1. Start with a Small Pilot Sweep

Test your setup with limited runs:

```yaml
run_cap: 5  # Just 5 runs to test
parameters:
  lr:
    values: [1e-4, 1e-3]  # Only 2 values
  batch_size:
    value: 128  # Fixed
```

Verify everything works before scaling up.

### 2. Use Early Termination

Save compute by stopping bad runs:

```yaml
early_terminate:
  type: hyperband
  min_iter: 3
```

### 3. Fix Non-Critical Parameters

Don't sweep everything! Fix parameters that matter less:

```yaml
parameters:
  epochs:
    value: 30  # Fixed for consistency
  seed:
    value: 42  # Fixed for reproducibility
  
  # Only sweep critical hyperparameters
  lr:
    distribution: log_uniform_values
    min: 1e-5
    max: 1e-2
```

### 4. Sweep in Stages

**Stage 1: Broad Search**

```yaml
lr:
  min: 1e-5
  max: 1e-2
run_cap: 30
```

**Stage 2: Narrow Search** (around best values from Stage 1)

```yaml
lr:
  min: 5e-4  # Narrowed based on Stage 1 results
  max: 2e-3
run_cap: 20
```

### 5. Monitor Compute Costs

Keep an eye on:
- Number of runs (`run_cap`)
- Epochs per run (reduce for sweeps)
- Early termination settings

### 6. Name Your Sweeps

Add a descriptive name when creating:

```bash
wandb sweep --name "lr_batch_sweep_v1" conf/sweep_config.yaml
```

## Troubleshooting

### Issue 1: "wandb: ERROR Error uploading"

**Cause**: Network issues or W&B API problems

**Solution**:
- Check internet connection
- Try again in a few minutes
- Use offline mode: `wandb agent --offline SWEEP_ID` (upload later)

### Issue 2: Agent crashes immediately

**Cause**: Invalid sweep configuration or Python errors

**Solution**:
1. Test the sweep script manually:
   ```bash
   python run_bioblobs_sweep.py
   ```
2. Validate YAML syntax:
   ```bash
   python -c "import yaml; yaml.safe_load(open('conf/sweep_config.yaml'))"
   ```
3. Check Python environment has all dependencies

### Issue 3: Hydra config not found

**Cause**: Running from wrong directory

**Solution**:
```bash
# Always run from project root
cd /home/wangx86/ongoing/BioBlobs
wandb agent SWEEP_ID
```

### Issue 4: Out of memory with larger batch sizes

**Cause**: Sweep tries batch sizes too large for GPU

**Solution**:
- Limit batch size range:
  ```yaml
  batch_size:
    values: [32, 64, 128]  # Remove 256
  ```
- Or add gradient accumulation in `run_bioblobs_sweep.py`:
  ```python
  trainer = pl.Trainer(
      accumulate_grad_batches=2,  # Effective batch size doubles
      ...
  )
  ```

### Issue 5: Sweep runs indefinitely

**Cause**: No `run_cap` set

**Solution**: Add to `conf/sweep_config.yaml`:
```yaml
run_cap: 50
```

### Issue 6: Can't see sweep results

**Cause**: Wrong project or not logged in

**Solution**:
1. Check you're logged in: `wandb whoami`
2. Verify project name matches: check `conf/training/baseline.yaml` → `wandb_project`
3. Check sweep URL: `https://wandb.ai/USERNAME/PROJECT/sweeps/SWEEP_ID`

## Advanced Topics

### Custom Metrics

Log additional metrics in `run_bioblobs_sweep.py`:

```python
# After test evaluation
wandb.log({
    "best_val_acc": best_val_acc,
    "final_test_acc": test_acc,
    "params_millions": total_params / 1e6,
    "train_time_seconds": train_time,
})
```

Then optimize a custom metric:

```yaml
metric:
  name: final_test_acc  # Or any custom metric
  goal: maximize
```

### Multi-Objective Optimization

Combine multiple goals (e.g., accuracy + model size):

```python
# In run_bioblobs_sweep.py
efficiency_score = test_acc - 0.01 * (total_params / 1e6)
wandb.log({"efficiency_score": efficiency_score})
```

```yaml
# In sweep_config.yaml
metric:
  name: efficiency_score
  goal: maximize
```

### Nested Parameters

For complex nested configs (like `node_h_dim: [100, 16]`):

```yaml
# sweep_config.yaml
parameters:
  node_h_dim_0:
    values: [50, 100, 150, 200]
  node_h_dim_1:
    value: 16  # Fixed
```

```python
# run_bioblobs_sweep.py
if 'node_h_dim_0' in sweep_config and 'node_h_dim_1' in sweep_config:
    cfg.encoders.node_h_dim = [
        sweep_config['node_h_dim_0'],
        sweep_config['node_h_dim_1']
    ]
```

## Complete Example Workflow

Here's a complete start-to-finish example:

```bash
# 1. Navigate to project
cd /home/wangx86/ongoing/BioBlobs

# 2. Activate environment (if needed)
# conda activate bioblobs

# 3. Login to W&B (one-time)
wandb login

# 4. Review/edit sweep config
nano conf/sweep_config.yaml

# 5. Initialize sweep
wandb sweep conf/sweep_config.yaml
# Output: wandb agent username/bioblobs-baseline/abc123xyz

# 6. Start multiple agents (e.g., 3 agents)
# Terminal 1:
wandb agent username/bioblobs-baseline/abc123xyz

# Terminal 2:
wandb agent username/bioblobs-baseline/abc123xyz

# Terminal 3:
wandb agent username/bioblobs-baseline/abc123xyz

# 7. Monitor at: https://wandb.ai/username/bioblobs-baseline/sweeps/abc123xyz

# 8. When satisfied with results, stop agents (Ctrl+C in each terminal)

# 9. Get best configuration
wandb sweep username/bioblobs-baseline/abc123xyz --best-run

# 10. Reproduce with production script
python run_bioblobs_lightning.py \
    training.lr=BEST_LR \
    training.batch_size=BEST_BATCH \
    # ... other best hyperparameters
```

## Summary

You now have everything needed for hyperparameter tuning with W&B Sweeps:

✅ **Two-script approach**: Production (`run_bioblobs_lightning.py`) vs. Tuning (`run_bioblobs_sweep.py`)  
✅ **Flexible configuration**: Easy to customize search space  
✅ **Efficient optimization**: Bayesian search + early termination  
✅ **Scalable**: Run multiple agents in parallel  
✅ **Well-integrated**: Works seamlessly with Hydra configs  

**Key commands to remember**:
```bash
wandb sweep conf/sweep_config.yaml    # Initialize
wandb agent SWEEP_ID                  # Run agent
```

Happy hyperparameter tuning! 🚀

## Additional Resources

- [W&B Sweeps Documentation](https://docs.wandb.ai/guides/sweeps)
- [Sweep Configuration Reference](https://docs.wandb.ai/guides/sweeps/configuration)
- [BioBlobs Main README](../README.md)
