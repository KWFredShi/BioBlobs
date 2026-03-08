#!/bin/bash

#SBATCH --job-name=bb_gvp_sweep
#SBATCH --partition=hgx
#SBATCH --account=oliver_lab
#SBATCH --nodelist=bf60
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --mem=32G
#SBATCH --output=/home/wangx86/ongoing/BioBlobs/sbatch_files/logs/%x-%j.out
#SBATCH --error=/home/wangx86/ongoing/BioBlobs/sbatch_files/logs/%x-%j.err

set -euo pipefail

REPO_DIR="/home/wangx86/ongoing/BioBlobs"
WANDB_BIN="${REPO_DIR}/.venv/bin/wandb"
SWEEP_ID="${SWEEP_ID:?Set SWEEP_ID to a sweep id or ENTITY/PROJECT/SWEEP_ID before calling sbatch.}"
WANDB_PROJECT="${WANDB_PROJECT:-BioBlobs}"
WANDB_ENTITY="${WANDB_ENTITY:-}"
AGENT_COUNT="${AGENT_COUNT:-1}"

cd "${REPO_DIR}"

export PYTHONUNBUFFERED=1
export HYDRA_FULL_ERROR=1

# Create the sweep first on a login node or interactively:
#   .venv/bin/wandb sweep conf/sweeps/baseline_gvp_ec_random.yaml
# Then submit this script with either:
#   SWEEP_ID=entity/project/sweep_id sbatch sbatch_files/baseline_gvp_sweep_agent.sh
# or:
#   WANDB_ENTITY=entity SWEEP_ID=sweep_id sbatch sbatch_files/baseline_gvp_sweep_agent.sh

if [[ "${SWEEP_ID}" == */*/* ]]; then
  SWEEP_PATH="${SWEEP_ID}"
else
  if [[ -z "${WANDB_ENTITY}" ]]; then
    echo "ERROR: Short SWEEP_ID provided without WANDB_ENTITY. Set WANDB_ENTITY=<entity> or pass SWEEP_ID=entity/project/sweep_id." >&2
    exit 2
  fi
  SWEEP_PATH="${WANDB_ENTITY}/${WANDB_PROJECT}/${SWEEP_ID}"
fi

echo "Launching W&B agent for sweep: ${SWEEP_PATH}"
srun "${WANDB_BIN}" agent --count "${AGENT_COUNT}" "${SWEEP_PATH}"
