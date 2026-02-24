---
name: Modular BioBlobs Framework
overview: Redesign BioBlobsFramework to be modular with pluggable encoders, optional partitioner/codebook, and configurable decoders using Hydra instantiate pattern. Create stub implementations for future extensibility.
todos: []
---

# Modular BioBlobs Framework Design

## Architecture Overview

Transform [`bioblobs_framework.py`](bioblobs_framework.py) into a modular framework with four swappable components:

```mermaid
graph LR
    Input[Protein Graph] --> Encoder
    Encoder[Encoder Module] --> EncOut[Node Features]
    EncOut --> Decision{Use Partitioner?}
    Decision -->|Yes| Partitioner[Partitioner Module]
    Decision -->|No| Pooling[Global Pooling]
    Partitioner --> ClusterFeats[Cluster Features]
    ClusterFeats --> CodebookQ{Use Codebook?}
    CodebookQ -->|Yes| Codebook[VQ Codebook]
    CodebookQ -->|No| Skip1[Pass Through]
    Codebook --> DecoderIn[Features]
    Skip1 --> DecoderIn
    Pooling --> DecoderIn
    DecoderIn --> Decoder[MLP Decoder]
    Decoder --> Output[Classification Logits]
```

## Component Structure

### 1. Unified Modules Directory Structure

All component base classes and implementations will be organized under `modules/`:

**Create: `modules/encoders/base_encoder.py`**

- Abstract base class `ProteinEncoder` with standard interface
- Methods: `forward()`, `get_output_dim()`, `get_num_parameters()`

**Create: `modules/encoders/gvp_encoder.py`** (wrapper)

- Import existing [`gvp/gvp_encoder.py`](gvp/gvp_encoder.py) implementation
- Re-export as `GVP_encoder` for consistency
- Already implements the encoder interface correctly

**Create: `modules/encoders/esm_encoder.py`** (stub)

- Class `ESM_encoder` with method signatures
- Raise `NotImplementedError` with message about ESM not yet implemented

**Create: `modules/encoders/gearnet_encoder.py`** (stub)

- Class `GearNet_encoder` with method signatures  
- Raise `NotImplementedError` with message about GearNet not yet implemented

### 2. Partitioner Module (Optional)

**Create: `modules/partitioners/base_partitioner.py`**

- Abstract base class `BasePartitioner`
- Methods: `forward()`, `update_epoch()`, `get_cardinality_loss()`

**Create: `modules/partitioners/bioblobs_partitioner.py`**

- Wrap existing `utils.models.Partitioner` with standard interface
- Support optional usage via config `enabled: true/false`

### 3. Codebook Module (Optional)

**Create: `modules/codebooks/base_codebook.py`**

- Abstract base class `BaseCodebook`
- Methods: `forward()`, `kmeans_init()`, `entropy_loss()`, `differentiable_presence()`

**Create: `modules/codebooks/vq_codebook.py`**

- Wrap existing `utils.models.VQCodebookEMA` with standard interface
- Support optional usage via config `enabled: true/false`

### 4. Decoder Implementations

**Create: `modules/decoders/base_decoder.py`**

- Abstract base class `BaseDecoder`
- Methods: `forward(features, mask=None)` → logits

**Create: `modules/decoders/mlp_decoder.py`**

- Simple MLP classifier: `Linear → ReLU → Dropout → Linear → ReLU → Dropout → Linear`
- Takes input_dim and num_classes from config
- Replaces current attention-based decoder (GlobalClusterAttention, FeatureWiseGateFusion)

### 5. Modular BioBlobsFramework

**Redesign: [`bioblobs_framework.py`](bioblobs_framework.py)**

Transform into orchestrator class with stub methods:

```python
class BioBlobsFramework(nn.Module):
    def __init__(self, cfg: DictConfig):
        """Initialize modular framework from config dict using Hydra instantiate."""
        pass
    
    def forward(self, h_V, edge_index, h_E, seq=None, batch=None, return_importance=False):
        """Main forward pass through encoder → partitioner → codebook → decoder."""
        pass
    
    def compute_loss(self, logits, labels):
        """Compute classification loss."""
        pass
    
    def compute_total_loss(self, logits, labels, extra):
        """Compute total loss with VQ, coverage, and cardinality components."""
        pass
    
    def predict(self, h_V, edge_index, h_E, seq=None, batch=None):
        """Get class predictions."""
        pass
    
    def predict_proba(self, h_V, edge_index, h_E, seq=None, batch=None):
        """Get class probabilities."""
        pass
    
    def update_epoch(self):
        """Update epoch counter for temperature annealing."""
        pass
    
    def freeze_backbone_for_codebook(self):
        """Freeze encoder and decoder, train only codebook."""
        pass
    
    def unfreeze_all(self):
        """Unfreeze all parameters."""
        pass
    
    def extract_cluster_embeddings(self, h_V, edge_index, h_E, seq=None, batch=None):
        """Extract cluster embeddings without quantization."""
        pass
    
    def kmeans_init_from_loader(self, loader, max_batches=50, device=None):
        """Initialize codebook with k-means."""
        pass
    
    def get_cluster_analysis(self, h_V, edge_index, h_E, seq=None, batch=None):
        """Get cluster importance scores and statistics."""
        pass
    
    def _pool_nodes(self, node_features, batch):
        """Pool node features to graph level."""
        pass
    
    def _build_encoder(self, cfg):
        """Build encoder from config using hydra.utils.instantiate."""
        pass
    
    def _build_partitioner(self, cfg):
        """Build partitioner if enabled, else return None."""
        pass
    
    def _build_codebook(self, cfg):
        """Build codebook if enabled, else return None."""
        pass
    
    def _build_decoder(self, cfg):
        """Build decoder from config using hydra.utils.instantiate."""
        pass
```

### 6. Configuration Files

**Update: `conf/encoders/gvp.yaml`**

```yaml
_target_: modules.encoders.gvp_encoder.GVP_encoder
node_in_dim: [6, 3]
node_h_dim: [100, 16]
edge_in_dim: [32, 1]
edge_h_dim: [32, 1]
num_layers: 3
drop_rate: 0.1
pooling: sum
seq_in: false
```

**Create: `conf/encoders/esm.yaml`** (stub config)

```yaml
_target_: modules.encoders.esm_encoder.ESM_encoder
# ESM-specific config parameters (TBD)
```

**Create: `conf/encoders/gearnet.yaml`** (stub config)

```yaml
_target_: modules.encoders.gearnet_encoder.GearNet_encoder
# GearNet-specific config parameters (TBD)
```

**Create: `conf/partitioners/bioblobs.yaml`**

```yaml
_target_: modules.partitioners.bioblobs_partitioner.BioBlobsPartitioner
enabled: true
nfeat: 100  # Should match encoder output dim
max_clusters: 5
nhid: 50
k_hop: 1
cluster_size_max: 15
termination_threshold: 0.95
tau_init: 1.0
tau_min: 0.1
tau_decay: 0.95
lambda_card: 0.005
```

**Create: `conf/partitioners/none.yaml`** (disable partitioning)

```yaml
enabled: false
```

**Create: `conf/codebook/vqcodebook.yaml`**

```yaml
_target_: modules.codebooks.vq_codebook.VQCodebook
enabled: true
codebook_size: 512
codebook_dim: null  # Uses encoder output dim
beta: 0.25
decay: 0.99
eps: 1e-5
distance: l2
cosine_normalize: false
```

**Create: `conf/codebook/none.yaml`** (disable codebook)

```yaml
enabled: false
```

**Create: `conf/decoders/mlp.yaml`**

```yaml
_target_: modules.decoders.mlp_decoder.MLPDecoder
hidden_multipliers: [4, 2]  # Creates layers [input_dim*4, input_dim*2, num_classes]
drop_rate: 0.1
```

**Update: `conf/develop.yaml`**

```yaml
defaults:
  - datasets: ec
  - encoders: gvp
  - partitioners: bioblobs  # or 'none' to disable
  - codebook: vqcodebook    # or 'none' to disable
  - decoders: mlp
  - _self_

# Framework will auto-determine num_classes from dataset
# Framework will auto-wire encoder output_dim to decoder input_dim
```

## Implementation Order

1. Create base classes for all components
2. Create stub implementations (ESM, GearNet encoders)
3. Wrap existing implementations (Partitioner, VQCodebook)
4. Create simple MLP decoder (remove attention components)
5. Redesign BioBlobsFramework as orchestrator with stub methods
6. Create all config YAML files
7. Update documentation with usage examples

## Key Design Decisions

- **Hydra Instantiate**: Use `_target_` in YAML configs for component creation
- **Optional Components**: Partitioner and codebook can be disabled via `enabled: false`
- **Simplified Decoder**: Replace attention-based fusion with simple MLP (GlobalClusterAttention, FeatureWiseGateFusion removed)
- **Pooling Fallback**: When partitioner disabled, use global pooling (mean/max/sum) + MLP decoder
- **Loss Handling**: Framework automatically adjusts loss computation based on enabled components

## Files to Modify

- [`bioblobs_framework.py`](bioblobs_framework.py) - Complete redesign as orchestrator
- Remove: GlobalClusterAttention, FeatureWiseGateFusion, cluster_attention from current implementation

## Files to Create

New unified `modules/` directory structure:

```
modules/
  __init__.py
  
  encoders/
    __init__.py
    base_encoder.py
    gvp_encoder.py (wrapper around gvp/gvp_encoder.py)
    esm_encoder.py (stub)
    gearnet_encoder.py (stub)
  
  partitioners/
    __init__.py
    base_partitioner.py
    bioblobs_partitioner.py (wrapper around utils.models.Partitioner)
  
  codebooks/
    __init__.py
    base_codebook.py
    vq_codebook.py (wrapper around utils.models.VQCodebookEMA)
  
  decoders/
    __init__.py
    base_decoder.py
    mlp_decoder.py
```