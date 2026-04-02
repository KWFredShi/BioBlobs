#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES=2

# --- random splits ---

python bioblobs/analysis/run_blob_robustness.py \
  --seed-eval-dir outputs/mil/ec_l3/random/esm2_static/bioblobs/seed_eval/best_of_xwang38438__BioBlobs__pnhtkxtu \
  --split val \
  --output-dir outputs/analysis/robustness/ec_l3_random_esm2_static_bioblobs

python bioblobs/analysis/run_blob_robustness.py \
  --seed-eval-dir outputs/mil/ec_l3/random/gearnet/bioblobs/seed_eval/best_of_xwang38438__BioBlobs__hae57ujb \
  --split val \
  --output-dir outputs/analysis/robustness/ec_l3_random_gearnet_bioblobs

python bioblobs/analysis/run_blob_robustness.py \
  --seed-eval-dir outputs/mil/ec_l3/random/gearnet_esm/bioblobs/seed_eval/best_of_xwang38438__BioBlobs__or5d2p4b \
  --split val \
  --output-dir outputs/analysis/robustness/ec_l3_random_gearnet_esm_bioblobs

python bioblobs/analysis/run_blob_robustness.py \
  --seed-eval-dir outputs/mil/ec_l3/random/gvp/bioblobs/seed_eval/best_of_xwang38438__BioBlobs__n119ncjc \
  --split val \
  --output-dir outputs/analysis/robustness/ec_l3_random_gvp_bioblobs

python bioblobs/analysis/run_blob_robustness.py \
  --seed-eval-dir outputs/mil/ec_l3/random/gvp_esm/bioblobs/seed_eval/best_of_xwang38438__BioBlobs__tia786oj \
  --split val \
  --output-dir outputs/analysis/robustness/ec_l3_random_gvp_esm_bioblobs

# --- structure splits ---

python bioblobs/analysis/run_blob_robustness.py \
  --seed-eval-dir outputs/mil/ec_l3/structure/esm2_static/bioblobs/seed_eval/best_of_xwang38438__BioBlobs__gwl1ufl9 \
  --split val \
  --output-dir outputs/analysis/robustness/ec_l3_structure_esm2_static_bioblobs

python bioblobs/analysis/run_blob_robustness.py \
  --seed-eval-dir outputs/mil/ec_l3/structure/gearnet/bioblobs/seed_eval/best_of_xwang38438__BioBlobs__cc0b89c7 \
  --split val \
  --output-dir outputs/analysis/robustness/ec_l3_structure_gearnet_bioblobs

python bioblobs/analysis/run_blob_robustness.py \
  --seed-eval-dir outputs/mil/ec_l3/structure/gearnet_esm/bioblobs/seed_eval/best_of_xwang38438__BioBlobs__ogwhnl2o \
  --split val \
  --output-dir outputs/analysis/robustness/ec_l3_structure_gearnet_esm_bioblobs

python bioblobs/analysis/run_blob_robustness.py \
  --seed-eval-dir outputs/mil/ec_l3/structure/gvp/bioblobs/seed_eval/best_of_xwang38438__BioBlobs__087p6enk \
  --split val \
  --output-dir outputs/analysis/robustness/ec_l3_structure_gvp_bioblobs

python bioblobs/analysis/run_blob_robustness.py \
  --seed-eval-dir outputs/mil/ec_l3/structure/gvp_esm/bioblobs/seed_eval/best_of_xwang38438__BioBlobs__0u18i9lg \
  --split val \
  --output-dir outputs/analysis/robustness/ec_l3_structure_gvp_esm_bioblobs
