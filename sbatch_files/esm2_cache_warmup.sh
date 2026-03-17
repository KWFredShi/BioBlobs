#!/bin/bash

#SBATCH --job-name=bb_esm2_warm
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
CONFIG_NAME="${CONFIG_NAME:-baseline_example}"
PRECOMPUTE_DEVICE="${PRECOMPUTE_DEVICE:-cuda}"
COMPOSE_OVERRIDES="${COMPOSE_OVERRIDES:-}"

cd "${REPO_DIR}"

export PYTHONUNBUFFERED=1
export HYDRA_FULL_ERROR=1

OVERRIDE_ARGS=(
  --config-name "${CONFIG_NAME}"
  --compose-override "encoders=esm2_static"
  --compose-override "encoders.precompute_missing=true"
  --compose-override "encoders.precompute_device=${PRECOMPUTE_DEVICE}"
)

if [[ -n "${COMPOSE_OVERRIDES}" ]]; then
  read -r -a OVERRIDES <<< "${COMPOSE_OVERRIDES}"
  for override in "${OVERRIDES[@]}"; do
    OVERRIDE_ARGS+=(--compose-override "${override}")
  done
fi

srun "${PYTHON_BIN}" run_prepare_esm2_cache.py "${OVERRIDE_ARGS[@]}"
