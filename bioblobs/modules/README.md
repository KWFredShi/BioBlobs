# BioBlobs Modular Components

This directory contains the modular components for the BioBlobs framework with a **pipeline architecture**, organized by functionality.

## Architecture Overview

The framework uses a **pipeline** built at initialization based on enabled components:

- **Simple Pipeline**: `Encoder → Pooling → Decoder`
- **Full Pipeline**: `Encoder → Partitioner → Codebook → Decoder`

All components communicate via `batch_data` objects, allowing flexible encoder types.

## Directory Structure

```
modules/
├── encoders/          # Protein structure encoders
│   ├── base_encoder.py      # Abstract base class for all encoders
│   ├── gvp_encoder.py       # GVP encoder (Geometric Vector Perceptron)
│   ├── esm_encoder.py       # ESM encoder (coming soon)
│   └── gearnet_encoder.py   # GearNet encoder (coming soon)
├── partitioners/      # Hierarchical partitioning modules (optional)
│   └── ...
├── codebooks/         # Vector quantization codebooks (optional)
│   └── ...
└── decoders/          # Classification decoders
    ├── base_decoder.py      # Abstract base class for all decoders
    └── mlp_decoder.py       # Simple MLP decoder
```

## Component Overview

### Encoders

Encoders process protein graph data and produce node-level feature representations.

**Base Interface (`ProteinEncoder`):**
- `forward(batch_data)` → batch_data (with node_features added)
- `get_output_dim()` → int
- `get_required_features()` → List[str]
- `_validate_batch_data(batch_data)` → raises AttributeError if features missing

**Available Encoders:**
- **GVP_encoder**: Geometric Vector Perceptron encoder for protein structures
  - Handles both scalar and vector features  
  - Respects SE(3) equivariance
  - Required features: `['node_s', 'node_v', 'edge_index', 'edge_s', 'edge_v', 'batch']`
  - Configurable via `conf/encoders/gvp.yaml`
- **GearNetEncoder / GearNetEdgeEncoder**: Relation-aware message passing baselines
  - Produce `node_features` for downstream partitioners/decoders
  - `GearNetEdgeEncoder` also consumes coordinates during encoding
  - Configurable via `conf/encoders/gearnet.yaml` and `conf/encoders/gearnet_edge.yaml`
- **PrecomputedNodeFeatureEncoder (`esm2_static`)**: Pass-through encoder for cached residue embeddings
  - Expects `node_features` to be pre-attached by the dataset featurizer
  - Configurable via `conf/encoders/esm2_static.yaml`

### Partitioners

Partitioners consume encoder outputs and emit flat cluster/blob tensors:

- `cluster_features: [total_clusters, D]`
- `cluster_batch: [total_clusters]`

**Available Partitioners:**
- **BioBlobsPartitioner**: Proposal-style local blob generator for MIL
  - Required features: `['node_features', 'batch', 'x']`
  - Optional feature: `mask`
  - Uses CA coordinates in `x` to build local residue candidates
  - Exposes `cluster_presence`, `seed_indices`, and soft assignment matrices for interpretability
- **DiffPoolPartitioner**: Learned soft clustering using graph topology
  - Required features: `['node_features', 'batch', 'edge_index']`
- **LouvainPartitioner**: Precomputed hard partition pooling
  - Required features: `['node_features', 'batch']` plus `partition` when available

### Decoders

Decoders take graph-level or cluster-level features and produce classification logits.

**Base Interface (`BaseDecoder`):**
- `forward(features)` → logits

**Available Decoders:**
- **MLPDecoder**: Simple multi-layer perceptron
  - Configurable hidden layer sizes via multipliers
  - Dropout for regularization
  - Configurable via `conf/decoders/mlp.yaml`

## Usage

Components are instantiated via Hydra configs and assembled into a pipeline.

### Example: Creating Framework

```python
from bioblobs_framework import BioBlobsFramework
from torch_geometric.data import Data, Batch
import torch

# Create framework (pipeline built automatically)
framework = BioBlobsFramework(cfg, num_classes=2)

# Create batch_data with required features
data = Data(
    node_s=torch.randn(100, 6),       # GVP scalar node features
    node_v=torch.randn(100, 3, 3),    # GVP vector node features
    edge_index=torch.randint(0, 100, (2, 300)),
    edge_s=torch.randn(300, 32),      # GVP scalar edge features
    edge_v=torch.randn(300, 1, 3),    # GVP vector edge features
)
batch_data = Batch.from_data_list([data])

# Forward pass through pipeline
logits, extra = framework(batch_data)
```

### Configuration Files

**GVP Encoder:**
```yaml
# conf/encoders/gvp.yaml
_target_: modules.encoders.gvp_encoder.GVP_encoder
node_in_dim: [6, 3]
node_h_dim: [100, 16]
edge_in_dim: [32, 1]
edge_h_dim: [32, 1]
num_layers: 3
drop_rate: 0.1
seq_in: false
```

**MLP Decoder:**
```yaml
# conf/decoders/mlp.yaml
_target_: modules.decoders.mlp_decoder.MLPDecoder
hidden_multipliers: [4, 2]
drop_rate: 0.1
# input_dim and num_classes auto-wired by framework
```

## Adding New Components

### Adding a New Encoder

1. Create `modules/encoders/my_encoder.py`
2. Inherit from `ProteinEncoder`
3. Implement required methods
4. Create config `conf/encoders/my_encoder.yaml`
5. Update `modules/encoders/__init__.py`

Example:

```python
from .base_encoder import ProteinEncoder
import torch.nn as nn
from typing import List

class MyEncoder(ProteinEncoder):
    def __init__(self, ...):
        super().__init__()
        # Your encoder architecture
    
    def get_required_features(self) -> List[str]:
        """Define what your encoder needs from batch_data."""
        return ['my_feature1', 'my_feature2', 'batch']
        
    def forward(self, batch_data):
        """Extract features, encode, add node_features to batch_data."""
        self._validate_batch_data(batch_data)  # Validate features
        
        # Extract encoder-specific features
        feat1 = batch_data.my_feature1
        feat2 = batch_data.my_feature2
        
        # Encode
        node_features = self._encode(feat1, feat2)
        
        # Add to batch_data
        batch_data.node_features = node_features
        return batch_data
    
    def get_output_dim(self):
        return self.output_dim
```

### Adding a New Decoder

1. Create `modules/decoders/my_decoder.py`
2. Inherit from `BaseDecoder`
3. Implement `forward()` method
4. Create config `conf/decoders/my_decoder.yaml`
5. Update `modules/decoders/__init__.py`

## Pipeline Operations

The framework uses callable pipeline operations defined in `modules/pipeline_ops.py`:

- **EncoderOp**: Executes encoder, adds `node_features` to batch_data
- **PoolingOp**: Pools node features to graph level, adds `graph_features`
- **DecoderOp**: Decodes graph features to logits
- **PartitionerOp**: Runs the partitioner and forwards partitioner losses / metrics
- **CodebookOp**: (stub) For vector quantization

Each operation has signature: `(batch_data, extra) → (result, extra)`

## Testing

Run the framework validation test:

```bash
python test_scripts/test_modular_framework.py
```

This will:
- Instantiate components via Hydra configs
- Build pipeline automatically
- Test forward pass with batch_data objects
- Verify feature validation
- Test predictions, loss, and backward pass
- Report parameter counts

## Configuration

Components are selected via the main config file:

```yaml
# conf/develop.yaml
defaults:
  - encoders: gvp           # Select encoder
  - partitioners: diffpool  # Default learned partitioner
  - codebooks: none         # Disable codebook
  - decoders: mlp          # Select decoder

pooling: mean  # Pooling strategy when partitioner disabled
```
