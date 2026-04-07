#!/usr/bin/env bash
set -euo pipefail

BASE_CFG=outputs/mil/ec_l3/random/esm2_static/bioblobs/seed_eval/best_of_xwang38438__BioBlobs__pnhtkxtu/seed_0/resolved_config.yaml
OUT_DIR=outputs/em_bioblobs/ec_l3/random/esm2_static/bioblobs_robust_strong/seed_eval
OVERRIDE=partitioners.membership_entropy_weight=1.0e-2

echo "=== Launching 3 seeds in parallel (entropy_weight=1e-2) ==="

CUDA_VISIBLE_DEVICES=0 python scripts/run_em_seed_eval.py --seed 0 --base-config $BASE_CFG --output-dir $OUT_DIR $OVERRIDE &
CUDA_VISIBLE_DEVICES=1 python scripts/run_em_seed_eval.py --seed 1 --base-config $BASE_CFG --output-dir $OUT_DIR $OVERRIDE &
CUDA_VISIBLE_DEVICES=2 python scripts/run_em_seed_eval.py --seed 2 --base-config $BASE_CFG --output-dir $OUT_DIR $OVERRIDE &
wait

echo "=== Aggregating results ==="

python scripts/run_em_seed_eval.py --aggregate-only --base-config $BASE_CFG --output-dir $OUT_DIR $OVERRIDE

echo "=== Running robustness analysis ==="

CUDA_VISIBLE_DEVICES=0 python bioblobs/analysis/run_blob_robustness.py \
  --seed-eval-dir $OUT_DIR \
  --split val \
  --output-dir outputs/em_bioblobs/analysis/robustness/ec_l3_random_esm2_static_bioblobs_robust_strong

echo "=== Done ==="
