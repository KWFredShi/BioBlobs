#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES=3

# --- random splits ---

python bioblobs/analysis/run_blob_robustness.py \
  --seed-eval-dir outputs/mil/ec_l4/random/esm2_static/bioblobs/seed_eval/best_of_xwang38438__BioBlobs__cht4fesc \
  --split val \
  --output-dir outputs/analysis/robustness/ec_l4_random_esm2_static_bioblobs

python bioblobs/analysis/run_blob_robustness.py \
  --seed-eval-dir outputs/mil/ec_l4/random/gearnet/bioblobs/seed_eval/best_of_xwang38438__BioBlobs__fuid7vzw \
  --split val \
  --output-dir outputs/analysis/robustness/ec_l4_random_gearnet_bioblobs

python bioblobs/analysis/run_blob_robustness.py \
  --seed-eval-dir outputs/mil/ec_l4/random/gearnet_esm/bioblobs/seed_eval/best_of_xwang38438__BioBlobs__8klkxqqq \
  --split val \
  --output-dir outputs/analysis/robustness/ec_l4_random_gearnet_esm_bioblobs

python bioblobs/analysis/run_blob_robustness.py \
  --seed-eval-dir outputs/mil/ec_l4/random/gvp/bioblobs/seed_eval/best_of_xwang38438__BioBlobs__w6k1c6ik \
  --split val \
  --output-dir outputs/analysis/robustness/ec_l4_random_gvp_bioblobs

python bioblobs/analysis/run_blob_robustness.py \
  --seed-eval-dir outputs/mil/ec_l4/random/gvp_esm/bioblobs/seed_eval/best_of_xwang38438__BioBlobs__n8ucfscp \
  --split val \
  --output-dir outputs/analysis/robustness/ec_l4_random_gvp_esm_bioblobs

# --- structure splits ---

python bioblobs/analysis/run_blob_robustness.py \
  --seed-eval-dir outputs/mil/ec_l4/structure/esm2_static/bioblobs/seed_eval/best_of_xwang38438__BioBlobs__c7k1bxdt \
  --split val \
  --output-dir outputs/analysis/robustness/ec_l4_structure_esm2_static_bioblobs

python bioblobs/analysis/run_blob_robustness.py \
  --seed-eval-dir outputs/mil/ec_l4/structure/gearnet/bioblobs/seed_eval/best_of_xwang38438__BioBlobs__mnnfb617 \
  --split val \
  --output-dir outputs/analysis/robustness/ec_l4_structure_gearnet_bioblobs

python bioblobs/analysis/run_blob_robustness.py \
  --seed-eval-dir outputs/mil/ec_l4/structure/gearnet_esm/bioblobs/seed_eval/best_of_xwang38438__BioBlobs__05zm04iy \
  --split val \
  --output-dir outputs/analysis/robustness/ec_l4_structure_gearnet_esm_bioblobs

python bioblobs/analysis/run_blob_robustness.py \
  --seed-eval-dir outputs/mil/ec_l4/structure/gvp/bioblobs/seed_eval/best_of_xwang38438__BioBlobs__pv6f2qg8 \
  --split val \
  --output-dir outputs/analysis/robustness/ec_l4_structure_gvp_bioblobs

python bioblobs/analysis/run_blob_robustness.py \
  --seed-eval-dir outputs/mil/ec_l4/structure/gvp_esm/bioblobs/seed_eval/best_of_xwang38438__BioBlobs__p3gcqdqm \
  --split val \
  --output-dir outputs/analysis/robustness/ec_l4_structure_gvp_esm_bioblobs
