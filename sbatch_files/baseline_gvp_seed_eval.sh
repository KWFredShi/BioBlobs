#!/bin/bash

#SBATCH --job-name=bb_gvp_seed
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
PYTHON_BIN="${REPO_DIR}/.venv/bin/python"
SWEEP_ID="${SWEEP_ID:?Set SWEEP_ID to a sweep id or ENTITY/PROJECT/SWEEP_ID before calling sbatch.}"
WANDB_PROJECT="${WANDB_PROJECT:-BioBlobs}"
WANDB_ENTITY="${WANDB_ENTITY:-}"
NUM_RUNS="${NUM_RUNS:-3}"
EXTRA_OVERRIDES="${EXTRA_OVERRIDES:-}"

cd "${REPO_DIR}"

export PYTHONUNBUFFERED=1
export HYDRA_FULL_ERROR=1

# The default is three sequential runs with fixed seeds [0, 1, 2].
# If this approaches your cluster wall-clock limit, submit with NUM_RUNS=1 or 2,
# or increase --time in this file.

if [[ "${SWEEP_ID}" == */*/* ]]; then
  SWEEP_PATH="${SWEEP_ID}"
else
  if [[ -z "${WANDB_ENTITY}" ]]; then
    echo "ERROR: Short SWEEP_ID provided without WANDB_ENTITY. Set WANDB_ENTITY=<entity> or pass SWEEP_ID=entity/project/sweep_id." >&2
    exit 2
  fi
  SWEEP_PATH="${WANDB_ENTITY}/${WANDB_PROJECT}/${SWEEP_ID}"
fi

if [[ -n "${EXTRA_OVERRIDES}" ]]; then
  read -r -a EXTRA_ARGS <<< "${EXTRA_OVERRIDES}"
else
  EXTRA_ARGS=()
fi

srun "${PYTHON_BIN}" run_baseline_seed_runs.py \
  --sweep-id "${SWEEP_PATH}" \
  --num-runs "${NUM_RUNS}" \
  "${EXTRA_ARGS[@]}"
