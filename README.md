[![arXiv](https://img.shields.io/badge/arXiv-2510.01632-b31b1b.svg)](https://arxiv.org/abs/2510.01632)
---

# BioBlobs: Differentiable Graph Partitioning for Protein Representation Learning

## Installation

Create environment:
```bash
conda create -n bioblobs python=3.12
conda activate bioblobs
```

Install dependencies:
```bash
# PyTorch with CUDA 12.8
pip install torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 --index-url https://download.pytorch.org/whl/cu128

# PyTorch Geometric
pip install torch_geometric
pip install pyg_lib torch_scatter torch_sparse torch_cluster torch_spline_conv -f https://data.pyg.org/whl/torch-2.7.0+cu128.html

# Other dependencies
pip install pytorch-lightning scikit-learn hydra-core omegaconf wandb tqdm numpy pandas matplotlib seaborn proteinshake 
```

## Usage

### Baseline Lightning Training (Encoder + Decoder Only)

`run_bioblobs_lightning.py` uses `conf/develop.yaml` by default.  
To run the baseline setting (encoder + decoder only), use `conf/baseline_example.yaml`.

Baseline run:

```bash
python run_bioblobs_lightning.py --config-name baseline_example
```

Baseline run with explicit overrides:

```bash
python run_bioblobs_lightning.py \
  --config-name baseline_example \
  training.epochs=100 \
  training.batch_size=128 \
  training.num_workers=8 \
  wandb.job_name=lightning_baseline
```

Notes:
- `baseline_example.yaml` sets `partitioners=none`, `codebooks=none`, `encoders=gvp`, `decoders=mlp`, and `pooling=mean`.
- `baseline_example.yaml` also overrides dataset defaults to `datasets.test_mode=false` and `datasets.edge_types=knn_30`.
- Enable W&B explicitly with `wandb.use_wandb=true` (default is `false`).
