# Add New Partitioners (e.g., Louvain, DiffPool) in BioBlobs

This guide explains exactly what to implement to add a new partitioner and validate it quickly with either baseline decoding (`MLP`) or MIL decoding.

## 1) Files You Need To Touch

Mandatory for a new partitioner:

1. Model architecture
- `bioblobs/modules/partitioners/<partitioner>.py` (new)
- `bioblobs/modules/partitioners/__init__.py` (export the class)

2. Hydra config
- `conf/partitioners/<partitioner>.yaml` (new)
- Select it at runtime with `partitioners=<partitioner>`

3. Optional training hooks (for soft clustering losses)
- `bioblobs/modules/pipeline_ops.py` (if you want to expose partitioner-specific outputs in `extra`)
- `bioblobs/training/train.py` (implement `_compute_partitioner_loss` / `_compute_partitioner_metrics`)

Important:
- The partitioner receives node embeddings from the encoder (`batch_data.node_features`).
- The partitioner must return cluster-level outputs for downstream pooling or MIL.
- Hard partitioners can use precomputed `batch_data.partition`; soft partitioners (DiffPool-like) usually infer assignment on the fly.

## 2) Partitioner Interface Contract

Your partitioner should inherit `BasePartitioner` (`bioblobs/modules/partitioners/base.py`) and implement:

- `forward(self, batch_data)`
- Validate required inputs with `self._validate_inputs(batch_data)`

Required input attributes:
- `batch_data.node_features` shape `[num_nodes, D]`
- `batch_data.batch` shape `[num_nodes]`
- Conditional: `batch_data.edge_index` for graph-aware learned partitioners
- Optional: `batch_data.partition`, `batch_data.mask`

Required output attributes:
- `batch_data.cluster_features` shape `[num_clusters_total, D_out]`
- `batch_data.cluster_batch` shape `[num_clusters_total]`, values in `[0, ..., batch_size-1]`

Downstream expectations:
- Baseline path uses `PoolingOp` to pool `cluster_features -> graph_features`.
- MIL path uses `MILDecoder` directly on `cluster_features` and `cluster_batch`.

## 3) DiffPool-Style Soft Clustering (Example Design)

For each graph `i` with node features `X_i` and adjacency `A_i`:

1. Predict soft assignment:
- `S_i = softmax(f_assign(X_i, A_i), dim=-1)` with shape `[N_i, K_i]`

2. Pool node features to clusters:
- `X'_i = S_i^T X_i` with shape `[K_i, D]`

3. (Optional, if needed by your method) Pool adjacency:
- `A'_i = S_i^T A_i S_i`

4. Concatenate `X'_i` across graphs to form:
- `cluster_features = cat([X'_0, X'_1, ...], dim=0)`
- `cluster_batch = repeat_interleave(graph_ids, [K_0, K_1, ...])`

5. Optional regularizers:
- Link prediction loss (DiffPool-style)
- Assignment entropy loss
- Size balancing constraints

If you compute these losses, store them on `batch_data` (or expose through `extra`) so Lightning can add them to the total objective.

## 4) Minimal Skeleton (DiffPool-Like)

```python
import torch
import torch.nn as nn
from bioblobs.modules.partitioners.base import BasePartitioner


class DiffPoolPartitioner(BasePartitioner):
    def __init__(self, max_clusters=32, hidden_dim=128, pooling="mean", **kwargs):
        super().__init__(pooling=pooling)
        self.max_clusters = max_clusters
        self.assign_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, max_clusters),
        )

    def forward(self, batch_data):
        self._validate_inputs(batch_data)
        x = batch_data.node_features
        b = batch_data.batch

        cluster_features_all = []
        cluster_batch_all = []
        # Optional
        entropy_losses = []

        batch_size = int(b.max().item()) + 1
        for gid in range(batch_size):
            node_idx = (b == gid).nonzero(as_tuple=True)[0]
            x_g = x[node_idx]  # [N, D]

            # Soft assignment [N, K]
            logits = self.assign_mlp(x_g)
            s = torch.softmax(logits, dim=-1)

            # Cluster features [K, D]
            x_cluster = s.transpose(0, 1) @ x_g

            cluster_features_all.append(x_cluster)
            cluster_batch_all.append(torch.full((x_cluster.size(0),), gid, device=x.device, dtype=torch.long))

            # Example entropy regularization
            entropy = -(s * (s.clamp_min(1e-9).log())).sum(dim=-1).mean()
            entropy_losses.append(entropy)

        batch_data.cluster_features = torch.cat(cluster_features_all, dim=0)
        batch_data.cluster_batch = torch.cat(cluster_batch_all, dim=0)

        # Optional: expose losses for training hooks
        batch_data.diffpool_entropy_loss = torch.stack(entropy_losses).mean()
        return batch_data
```

Notes:
- Keep operations differentiable.
- Make sure every graph yields at least one cluster.
- Ensure `cluster_batch` has valid graph IDs and no gaps.

## 5) Add Hydra Config

Create `conf/partitioners/diffpool.yaml`:

```yaml
_target_: bioblobs.modules.partitioners.diffpool.DiffPoolPartitioner
name: diffpool
enabled: true
pooling: mean

# DiffPool-specific params
max_clusters: 32
hidden_dim: 100
temperature: 1.0
entropy_weight: 0.1
link_weight: 1.0
```

Then export it in `bioblobs/modules/partitioners/__init__.py`.

## 6) Wiring Options

Option A: Baseline decoder (`MLP`)
- Pipeline becomes `Encoder -> Partitioner -> Pooling -> Decoder`
- Command example:

```bash
python run_bioblobs_lightning.py --config-name baseline_example \
  partitioners=diffpool \
  datasets.test_mode=true \
  training.epochs=1 \
  training.batch_size=8 \
  training.num_workers=0 \
  wandb.use_wandb=false
```

Option B: MIL decoder
- Pipeline becomes `Encoder -> Partitioner -> MILDecoder`
- Command example:

```bash
python run_bioblobs_mil.py \
  partitioners=diffpool \
  datasets.test_mode=true \
  training.epochs=1 \
  training.batch_size=8 \
  training.num_workers=0 \
  wandb.use_wandb=false
```

## 7) Optional: Add Partitioner Losses To Training

Current Lightning hooks should receive partitioner outputs via `extra`:
- `BioBlobsLightningModule._compute_partitioner_loss`
- `BioBlobsLightningModule._compute_partitioner_metrics`

To train DiffPool regularizers:
1. Expose losses from partitioner output (for example, via `batch_data.diffpool_entropy_loss`)
2. Add extraction logic in `pipeline_ops.py` to place these tensors into `extra`
3. Implement the two methods in `train.py` to combine/log them

Keep this optional for first integration; start with forward-pass correctness first.

## 8) Validation Checklist

1. Shape checks:
- `cluster_features` is 2D
- `cluster_batch` length equals number of clusters
- `cluster_batch.min() >= 0`
- `cluster_batch.max() == batch_size - 1`

2. Numerical checks:
- No NaN/Inf in cluster outputs
- Loss terms are finite

3. Pipeline checks:
- Baseline run reaches validation/test
- MIL run reaches validation/test and produces logits shape `[batch_size, num_classes]`

4. Sanity checks:
- Vary `max_clusters` and ensure behavior is stable
- Check GPU memory (DiffPool can be expensive for large `K`)

## 9) Common Failure Points

1. Missing required fields on batch data
- Partitioner assumes `node_features` exists; encoder may have failed upstream

2. Invalid `cluster_batch`
- Non-contiguous or out-of-range graph IDs break MIL/batch accounting

3. Empty clusters or zero-cluster graphs
- Ensure each graph contributes at least one cluster

4. Unstable soft assignments
- Use temperature, entropy regularization, or clipping to avoid collapse

5. Trying to debug everything at once
- First pass: make forward path stable
- Second pass: add regularizers and metrics
