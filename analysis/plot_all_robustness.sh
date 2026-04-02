#!/usr/bin/env bash
set -euo pipefail

python analysis/figures/plot_robustness.py --ec-level 3 --split random
python analysis/figures/plot_robustness.py --ec-level 3 --split structure
python analysis/figures/plot_robustness.py --ec-level 4 --split random
python analysis/figures/plot_robustness.py --ec-level 4 --split structure
