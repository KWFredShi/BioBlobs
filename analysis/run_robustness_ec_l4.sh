#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES=3

python bioblobs/analysis/run_blob_robustness.py \
  --seed-eval-dir outputs/mil/ec_l4/random/gearnet_esm/bioblobs/seed_eval/best_of_xwang38438__BioBlobs__8klkxqqq \
  --split val \
  --output-dir outputs/analysis/robustness/ec_l4_random_gearnet_esm_bioblobs


python bioblobs/analysis/run_blob_robustness.py \
  --seed-eval-dir outputs/mil/ec_l4/random/esm2_static/bioblobs/seed_eval/best_of_xwang38438__BioBlobs__cht4fesc \
  --split val \
  --output-dir outputs/analysis/robustness/ec_l4_random_esm2_static_bioblobs
