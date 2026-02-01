# BioBlobs Framework Refactoring Summary

## Overview

Successfully refactored the BioBlobs framework to use a **pipeline architecture** with unified `batch_data` interface. This eliminates redundant forward functions and makes the framework flexible for different encoder types.

## Key Changes

### 1. Unified Batch Data Interface

**Before:**
```python
forward(h_V, edge_index, h_E, seq=None, batch=None)
```

**After:**
```python
forward(batch_data)  # Single object containing all features
```

**Benefits:**
- Different encoders can extract what they need
- Early validation of required features
- Cleaner interface

### 2. Pipeline Architecture

**Before:** Three separate forward methods with branching logic
```python
def forward(...)
def _forward_simple(...)
def _forward_with_partitioner(...)
```

**After:** Single forward that executes a pipeline built at initialization
```python
def __init__(self, cfg, num_classes):
    self.pipeline = self._build_pipeline()  # Build once

def forward(self, batch_data):
    result = batch_data
    for operation in self.pipeline:
        result, extra = operation(result, extra)
    return result, extra
```

**Pipelines:**
- Simple: `[EncoderOp, PoolingOp, DecoderOp]`
- Full: `[EncoderOp, PartitionerOp, CodebookOp, DecoderOp]`

### 3. Updated Encoder Interface

**New base class requirements:**
```python
class ProteinEncoder(ABC):
    @abstractmethod
    def forward(self, batch_data):
        """Accept batch_data, return updated batch_data with node_features"""
        
    @abstractmethod
    def get_required_features(self) -> List[str]:
        """Return list of required batch_data attributes"""
    
    def _validate_batch_data(self, batch_data):
        """Validate at runtime"""
```

**GVP_encoder implementation:**
```python
def get_required_features(self):
    return ['node_s', 'node_v', 'edge_index', 'edge_s', 'edge_v', 'batch']

def forward(self, batch_data):
    self._validate_batch_data(batch_data)  # Early error detection
    # Extract GVP-specific features
    h_V = (batch_data.node_s, batch_data.node_v)
    # ... encode ...
    batch_data.node_features = node_features
    return batch_data
```

### 4. Full GVP Implementation in Modules

Moved full implementation from `gvp/gvp_encoder.py` to `modules/encoders/gvp_encoder.py`:
- No more wrapper dependency
- Direct implementation in modules
- Updated to use batch_data interface

### 5. Pipeline Operations

Created callable wrappers in `modules/pipeline_ops.py`:
- `EncoderOp`: Wraps encoder
- `PoolingOp`: Pools node features to graph level
- `DecoderOp`: Wraps decoder
- `PartitionerOp`: (stub for future)
- `CodebookOp`: (stub for future)

Each operation has signature: `(batch_data, extra) → (result, extra)`

## Architecture Diagram

```
┌─────────────────────────────────────────────────────┐
│              BioBlobsFramework                      │
│                                                     │
│  __init__():                                        │
│    1. Build components (encoder, decoder, etc.)    │
│    2. Build pipeline based on config               │
│                                                     │
│  forward(batch_data):                               │
│    Execute pipeline operations in sequence          │
└─────────────────────────────────────────────────────┘
                        │
                        ▼
        ┌───────────────────────────────┐
        │       Pipeline Builder        │
        └───────────────────────────────┘
                 │              │
        Partitioner?            │
             │                  │
         ┌───┴──────┐           │
        YES         NO           │
         │           │           │
         │           ▼           │
         │    ┌──────────────┐  │
         │    │  Simple Path │  │
         │    └──────────────┘  │
         │    [Encoder,         │
         │     Pooling,         │
         │     Decoder]         │
         │                      │
         ▼                      │
    ┌──────────────┐            │
    │  Full Path   │            │
    └──────────────┘            │
    [Encoder,                   │
     Partitioner,               │
     Codebook?,                 │
     Decoder]                   │
                                │
                                ▼
                    Runtime Execution
```

## Files Changed

### Created:
- `modules/encoders/base_encoder.py` - New interface with `get_required_features()`
- `modules/encoders/gvp_encoder.py` - Full implementation with batch_data interface
- `modules/pipeline_ops.py` - Pipeline operation wrappers

### Modified:
- `bioblobs_framework.py` - Complete refactor with pipeline architecture
- `test_modular_framework.py` - Updated for batch_data interface

### Key Deletions:
- Removed three separate forward methods
- Removed direct wrapping of `gvp/gvp_encoder.py`

## Benefits

### 1. Flexibility
- ✅ Easy to add new encoder types (ESM, GearNet)
- ✅ Each encoder defines its own required features
- ✅ No branching logic in forward pass

### 2. Early Error Detection
```python
# Error caught at first call, not deep in pipeline
encoder.forward(incomplete_batch_data)
# AttributeError: GVP_encoder requires features ['node_s', 'node_v', ...], 
#                 but batch_data is missing: ['node_v', 'edge_s']
```

### 3. Cleaner Code
- Single forward function
- No redundant code paths
- Pipeline built once at init

### 4. Extensibility
```python
# Adding new operation is simple
class MyNewOp:
    def __call__(self, batch_data, extra):
        # Process batch_data
        return batch_data, extra

# Add to pipeline
pipeline.append(MyNewOp())
```

## Testing

Run validation test:
```bash
python test_modular_framework.py
```

Tests:
1. ✅ Component instantiation via Hydra
2. ✅ Pipeline construction
3. ✅ Forward pass with batch_data
4. ✅ Feature validation
5. ✅ Predictions and loss
6. ✅ Backward pass
7. ✅ Missing feature detection

## Example Usage

```python
from torch_geometric.data import Data, Batch

# Create protein data
data = Data(
    node_s=torch.randn(100, 6),
    node_v=torch.randn(100, 3, 3),
    edge_index=torch.randint(0, 100, (2, 300)),
    edge_s=torch.randn(300, 32),
    edge_v=torch.randn(300, 1, 3),
)
batch_data = Batch.from_data_list([data])

# Forward pass
logits, extra = framework(batch_data)

# Predictions
predictions = framework.predict(batch_data)
probabilities = framework.predict_proba(batch_data)
```

## Future Extensions

### Adding New Encoder Types

```python
class ESM_encoder(ProteinEncoder):
    def get_required_features(self):
        return ['seq', 'batch']  # Only needs sequence
    
    def forward(self, batch_data):
        self._validate_batch_data(batch_data)
        seq = batch_data.seq
        # ... encode with ESM ...
        batch_data.node_features = encoded
        return batch_data
```

### Enabling Partitioner

1. Implement `PartitionerOp.__call__`
2. Set `conf/partitioners/bioblobs.yaml` with `enabled: true`
3. Pipeline automatically includes it

## Breaking Changes

### For Training Scripts:
**Before:**
```python
h_V = (batch.node_s, batch.node_v)
h_E = (batch.edge_s, batch.edge_v)
logits, extra = model(h_V, batch.edge_index, h_E, batch=batch.batch)
```

**After:**
```python
logits, extra = model(batch)  # Pass entire batch object
```

### For Encoder Development:
- Must implement `get_required_features()`
- Must accept `batch_data` instead of unpacked arguments
- Must return updated `batch_data`

## Migration Guide

1. Update encoder configs to use `modules.encoders.*`
2. Update training loops to pass `batch_data` directly
3. Ensure batch objects have required features for chosen encoder
4. Update any code that called `_forward_simple` or `_forward_with_partitioner`

## Summary

The refactoring successfully achieves:
- ✅ Single unified forward function
- ✅ Pipeline architecture built at init
- ✅ Encoder flexibility via batch_data interface
- ✅ Early feature validation
- ✅ Full GVP implementation in modules
- ✅ Cleaner, more maintainable code
- ✅ Easy extensibility for new components

All tests passing! 🎉
