# Add New Encoders (e.g., GVP, GearNet) in BioBlobs

This guide explains exactly what to implement to add a new encoder and validate it quickly with the baseline experiment setting.

## 1) Files You Need To Touch

Mandatory for a new encoder:

1. Model architecture
- `bioblobs/modules/encoders/<encoder>_encoder.py` (new)
- `bioblobs/modules/encoders/__init__.py` (export the class)
- Optional helper folder if the encoder has many blocks:
  `bioblobs/modules/encoders/<encoder>/...`

2. Hydra config
- `conf/encoders/<encoder>.yaml` (new)
- You will select it at runtime with `encoders=<encoder>`

3. Dataset featurization (critical)
- `bioblobs/datasets/proteinshake_dataset.py`
- Add encoder switch in `ProteinClassificationDataset.__getitem__`
- Implement `_featurize_as_graph_<encoder>()`
- Scope of this guide: EC/proteinshake path only (ignore GO for now)

4. Dependencies (if required)
- `requirements.txt` (only if your encoder needs new libs)

Important: in this repo, model selection and featurization selection are separate.
- Model config uses `encoders=<encoder>` (Hydra object in `cfg.encoders`)
- Dataset featurization uses `datasets.encoder=<encoder>` (string in `cfg.datasets.encoder`)
- For a new encoder run, set both.

## 2) Encoder Interface Contract

Your encoder must inherit `ProteinEncoder` (`bioblobs/modules/encoders/base_encoder.py`) and implement:

- `get_required_features(self) -> List[str]`
- `forward(self, batch_data)` and set `batch_data.node_features`
- `get_output_dim(self) -> int`

`BioBlobsFramework` uses `encoder.get_output_dim()` to auto-wire decoder input size, so this must be correct.

Minimal skeleton:

```python
from typing import List
import torch
import torch.nn as nn
from bioblobs.modules.encoders.base_encoder import ProteinEncoder


class GearNetEncoder(ProteinEncoder):
    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int = 4):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def get_required_features(self) -> List[str]:
        return ["node_feat", "edge_index", "batch"]

    def forward(self, batch_data):
        self._validate_batch_data(batch_data)
        x = batch_data.node_feat
        batch_data.node_features = self.net(x)
        return batch_data

    def get_output_dim(self) -> int:
        return self.hidden_dim
```

## 3) Add Featurization For The New Encoder

In `bioblobs/datasets/proteinshake_dataset.py`:

1. Update `__getitem__`:

```python
if self.encoder == "gvp":
    return self._featurize_as_graph_gvp(self.data_list[i])
elif self.encoder == "gearnet":
    return self._featurize_as_graph_gearnet(self.data_list[i])
```

2. Implement `_featurize_as_graph_gearnet(self, protein)` to return `torch_geometric.data.Data(...)` containing exactly the fields returned by `get_required_features()`.

3. Keep label and metadata fields:
- Must include `y` for training
- Keep `name`, and optional `partition` if present

4. Keep numeric stability:
- Use `torch.nan_to_num(...)` where needed (same style as GVP path)

## 4) Add Encoder Config

Create `conf/encoders/gearnet.yaml`:

```yaml
_target_: bioblobs.modules.encoders.gearnet_encoder.GearNetEncoder
input_dim: 128
hidden_dim: 256
num_layers: 4
drop_rate: 0.1
```

Then export it in `bioblobs/modules/encoders/__init__.py`.

## 5) Quick Validation (Baseline Path)

Use the baseline script and disable partitioner/codebook through `baseline_example`:

```bash
python run_bioblobs_lightning.py --config-name baseline_example \
  encoders=gearnet \
  datasets.encoder=gearnet \
  datasets.test_mode=true \
  training.epochs=1 \
  training.batch_size=8 \
  training.num_workers=0 \
  wandb.use_wandb=false
```

Pass criteria:
- Pipeline print shows your encoder class name
- No `Unknown encoder` / `NotImplementedError` from dataset
- No missing feature error from `_validate_batch_data`
- Run reaches validation/test and logs `test_acc`

## 6) Baseline Comparison Run

After smoke test, run a comparable baseline:

```bash
python run_bioblobs_lightning.py --config-name baseline_example \
  encoders=gearnet \
  datasets.encoder=gearnet \
  datasets.test_mode=false \
  datasets.edge_types=knn_30 \
  training.epochs=10 \
  training.batch_size=128 \
  training.num_workers=8 \
  wandb.job_name=baseline_gearnet
```

Compare this run with GVP baseline under the same training/data settings.

## 7) Common Failure Points

1. `ValueError: Unknown encoder ...`
- You forgot to add the new branch in `ProteinClassificationDataset.__getitem__`

2. `NotImplementedError("GearNet encoder is not yet implemented")`
- Replace placeholder branch with real featurization

3. `AttributeError ... missing features`
- Dataset output fields do not match `get_required_features()`

4. Decoder shape mismatch
- `get_output_dim()` does not match encoder output feature size

5. Cache confusion when changing edge construction
- If `datasets.edge_types` changes, clear `data/ec_proteinshake/cache/*.pt` to rebuild cached structures for new edge settings

## 8) Practical Recommendation For GearNet

Implement in this order:

1. `gearnet_encoder.py` with a tiny forward path + correct interface  
2. `conf/encoders/gearnet.yaml` + `__init__.py` export  
3. `_featurize_as_graph_gearnet()` in dataset and `__getitem__` switch  
4. Run 1-epoch smoke test (`datasets.test_mode=true`)  
5. Run baseline comparison and record `val_acc` / `test_acc`

This order gives fast failure if wiring is wrong, before expensive training.
