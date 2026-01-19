# BioBlobs Modular Components

This directory contains the modular components for the BioBlobs framework, organized by functionality.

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

Encoders process protein graph data (nodes, edges) and produce node-level feature representations.

**Base Interface (`ProteinEncoder`):**
- `forward(h_V, edge_index, h_E, seq=None)` → node_features
- `get_output_dim()` → int

**Available Encoders:**
- **GVP_encoder**: Geometric Vector Perceptron encoder for protein structures
  - Handles both scalar and vector features
  - Respects SE(3) equivariance
  - Configurable via `conf/encoders/gvp.yaml`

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

Components are instantiated via Hydra configs in the `conf/` directory.

### Example: GVP Encoder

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

### Example: MLP Decoder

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

class MyEncoder(ProteinEncoder):
    def __init__(self, ...):
        super().__init__()
        # Your encoder architecture
        
    def forward(self, h_V, edge_index, h_E, seq=None):
        # Encode protein graph
        return node_features
    
    def get_output_dim(self):
        return self.output_dim
```

### Adding a New Decoder

1. Create `modules/decoders/my_decoder.py`
2. Inherit from `BaseDecoder`
3. Implement `forward()` method
4. Create config `conf/decoders/my_decoder.yaml`
5. Update `modules/decoders/__init__.py`

## Testing

Run the framework validation test:

```bash
python test_modular_framework.py
```

This will:
- Instantiate components via Hydra configs
- Test the simple path (encoder → pooling → decoder)
- Verify forward pass and predictions
- Report parameter counts

## Configuration

Components are selected via the main config file:

```yaml
# conf/develop.yaml
defaults:
  - encoders: gvp           # Select encoder
  - partitioners: none      # Disable partitioner
  - codebooks: none         # Disable codebook
  - decoders: mlp          # Select decoder

pooling: mean  # Pooling strategy when partitioner disabled
```
