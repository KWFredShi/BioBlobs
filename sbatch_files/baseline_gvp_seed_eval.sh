#!/bin/bash

#SBATCH --job-name=bb_gvp_seed
#SBATCH --partition=hgx
#SBATCH --account=oliver_lab
#SBATCH --nodelist=bf64
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --mem=32G
#SBATCH --output=/home/wangx86/ongoing/BioBlobs/sbatch_files/logs/%x-%j.out
#SBATCH --error=/home/wangx86/ongoing/BioBlobs/sbatch_files/logs/%x-%j.err

set -euo pipefail

REPO_DIR="/home/wangx86/ongoing/BioBlobs"
PYTHON_BIN="${REPO_DIR}/.venv/bin/python"
SWEEP_ID="${SWEEP_ID:?Set SWEEP_ID to ENTITY/PROJECT/SWEEP_ID before calling sbatch.}"
NUM_RUNS="${NUM_RUNS:-3}"
EXTRA_OVERRIDES="${EXTRA_OVERRIDES:-}"

cd "${REPO_DIR}"

export PYTHONUNBUFFERED=1
export HYDRA_FULL_ERROR=1

# The default is three sequential runs with fixed seeds [0, 1, 2].
# If this approaches your cluster wall-clock limit, submit with NUM_RUNS=1 or 2,
# or increase --time in this file.

if [[ -n "${EXTRA_OVERRIDES}" ]]; then
  read -r -a EXTRA_ARGS <<< "${EXTRA_OVERRIDES}"
else
  EXTRA_ARGS=()
fi

srun "${PYTHON_BIN}" run_baseline_seed_runs.py \
  --sweep-id "${SWEEP_ID}" \
  --num-runs "${NUM_RUNS}" \
  "${EXTRA_ARGS[@]}"
