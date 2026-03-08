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
DATASET_SPLIT="${DATASET_SPLIT:?Set DATASET_SPLIT to random or structure before calling sbatch.}"
PRECOMPUTE_DEVICE="${PRECOMPUTE_DEVICE:-cuda}"
EXTRA_OVERRIDES="${EXTRA_OVERRIDES:-}"

cd "${REPO_DIR}"

export PYTHONUNBUFFERED=1
export HYDRA_FULL_ERROR=1

if [[ "${DATASET_SPLIT}" != "random" && "${DATASET_SPLIT}" != "structure" ]]; then
  echo "ERROR: DATASET_SPLIT must be either random or structure." >&2
  exit 2
fi

if [[ -n "${EXTRA_OVERRIDES}" ]]; then
  read -r -a EXTRA_ARGS <<< "${EXTRA_OVERRIDES}"
else
  EXTRA_ARGS=()
fi

srun "${PYTHON_BIN}" run_prepare_esm2_cache.py \
  --config-name baseline_example \
  --compose-override "encoders=esm2_static" \
  --compose-override "datasets.split=${DATASET_SPLIT}" \
  --compose-override "encoders.precompute_missing=true" \
  --compose-override "encoders.precompute_device=${PRECOMPUTE_DEVICE}" \
  "${EXTRA_ARGS[@]}"
