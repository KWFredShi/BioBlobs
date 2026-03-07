#!/bin/bash

#SBATCH --job-name=bb_gvp_sweep
#SBATCH --partition=hgx
#SBATCH --account=oliver_lab
#SBATCH --nodelist=bf64
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --mem=64G
#SBATCH --output=/home/wangx86/ongoing/BioBlobs/sbatch_files/logs/%x-%j.out
#SBATCH --error=/home/wangx86/ongoing/BioBlobs/sbatch_files/logs/%x-%j.err

set -euo pipefail

REPO_DIR="/home/wangx86/ongoing/BioBlobs"
WANDB_BIN="${REPO_DIR}/.venv/bin/wandb"
SWEEP_ID="${SWEEP_ID:?Set SWEEP_ID to ENTITY/PROJECT/SWEEP_ID before calling sbatch.}"
AGENT_COUNT="${AGENT_COUNT:-1}"

cd "${REPO_DIR}"

export PYTHONUNBUFFERED=1
export HYDRA_FULL_ERROR=1

# Create the sweep first on a login node or interactively:
#   .venv/bin/wandb sweep conf/sweeps/baseline_gvp_ec_random.yaml
# Then submit this script with:
#   SWEEP_ID=entity/project/sweep_id sbatch sbatch_files/baseline_gvp_sweep_agent.sh

srun "${WANDB_BIN}" agent --count "${AGENT_COUNT}" "${SWEEP_ID}"
