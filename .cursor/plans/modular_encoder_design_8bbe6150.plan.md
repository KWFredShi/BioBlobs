---
name: Modular Framework Validation - Encoder + Decoder Only
overview: Validate the modular BioBlobsFramework design with minimal components (GVP encoder + MLP decoder). Skip partitioner and codebook to keep implementation simple and focused on framework structure.
todos:
  - id: create-modules-structure
    content: Create modules/ directory with base classes
    status: pending
  - id: create-encoder-wrapper
    content: Create modules/encoders/gvp_encoder.py wrapper
    status: pending
  - id: create-decoder
    content: Create modules/decoders/mlp_decoder.py
    status: pending
  - id: update-framework
    content: Update BioBlobsFramework to use modular components (stub methods)
    status: pending
  - id: create-configs
    content: Create/update YAML configs for encoder and decoder
    status: pending
---

# Modular Framework Validation - Simple Path

## Overview

Validate the modular BioBlobsFramework design by implementing the simplest path:

**Encoder → Pooling → Decoder** (skip partitioner and codebook)

Focus on framework structure rather than detailed implementation. Keep methods as stubs with brief descriptions.

## Simple Validation Path

```mermaid
graph LR
    Input[Protein Graph] --> Encoder[GVP Encoder]
    Encoder --> NodeFeats[Node Features]
    NodeFeats --> Pool[Global Pooling]
    Pool --> Decoder[MLP Decoder]
    Decoder --> Output[Logits]
```

**What we're building:**
- Modular framework structure under `modules/`
- GVP encoder wrapper (reuse existing `gvp/gvp_encoder.py`)
- Simple MLP decoder
- BioBlobsFramework orchestrator with stub methods
- Config files for Hydra instantiate

**What we're skipping:**
- Partitioner (set `enabled: false`)
- Codebook (set `enabled: false`)
- Detailed implementations (use `pass` with docstrings)

## Implementation Steps

### 1. Create Base Module Structure

**Create: `modules/__init__.py`**
```python
"""Modular components for BioBlobs framework."""
```

**Create: `modules/encoders/__init__.py`**
```python
from .base_encoder import ProteinEncoder
from .gvp_encoder import GVP_encoder

__all__ = ['ProteinEncoder', 'GVP_encoder']
```

**Create: `modules/encoders/base_encoder.py`**
```python
from abc import ABC, abstractmethod
import torch.nn as nn

class ProteinEncoder(ABC, nn.Module):
    """Base class for protein structure encoders."""
    
    @abstractmethod
    def forward(self, h_V, edge_index, h_E, seq=None):
        """Encode protein graph to node features."""
        pass
    
    @abstractmethod
    def get_output_dim(self):
        """Return output feature dimension."""
        pass
```

**Create: `modules/encoders/gvp_encoder.py`**
```python
"""Wrapper for existing GVP encoder implementation."""
from gvp.gvp_encoder import GVP_encoder as _GVP_encoder
from .base_encoder import ProteinEncoder

class GVP_encoder(_GVP_encoder, ProteinEncoder):
    """GVP encoder compatible with modular framework."""
    pass  # Inherits all functionality from gvp.gvp_encoder.GVP_encoder
```

### 2. Create Decoder Module

**Create: `modules/decoders/__init__.py`**
```python
from .base_decoder import BaseDecoder
from .mlp_decoder import MLPDecoder

__all__ = ['BaseDecoder', 'MLPDecoder']
```

**Create: `modules/decoders/base_decoder.py`**
```python
from abc import ABC, abstractmethod
import torch.nn as nn

class BaseDecoder(ABC, nn.Module):
    """Base class for classification decoders."""
    
    @abstractmethod
    def forward(self, features):
        """Decode features to class logits."""
        pass
```

**Create: `modules/decoders/mlp_decoder.py`**
```python
import torch.nn as nn

class MLPDecoder(nn.Module):
    """Simple MLP decoder for classification."""
    
    def __init__(self, input_dim, num_classes, hidden_multipliers=[4, 2], drop_rate=0.1):
        """
        Args:
            input_dim: Input feature dimension
            num_classes: Number of output classes
            hidden_multipliers: List of multipliers for hidden layer sizes
            drop_rate: Dropout rate
        """
        pass
    
    def forward(self, features):
        """
        Args:
            features: [batch_size, input_dim]
        Returns:
            logits: [batch_size, num_classes]
        """
        pass
```

### 3. Update BioBlobsFramework (Stub Version)

**Update: `bioblobs_framework.py`**

Replace current implementation with modular orchestrator:

```python
import torch
import torch.nn as nn
from omegaconf import DictConfig
from hydra.utils import instantiate
from typing import Optional, Tuple

class BioBlobsFramework(nn.Module):
    """Modular framework orchestrating encoder, partitioner, codebook, and decoder."""
    
    def __init__(self, cfg: DictConfig, num_classes: int):
        """
        Initialize framework from Hydra config.
        
        Args:
            cfg: Config with keys 'encoders', 'partitioners', 'codebooks', 'decoders'
            num_classes: Number of output classes
        """
        super().__init__()
        # Build components using Hydra instantiate
        self.encoder = instantiate(cfg.encoders)
        self.partitioner = self._build_partitioner(cfg.partitioners)
        self.codebook = self._build_codebook(cfg.codebooks)
        self.decoder = self._build_decoder(cfg.decoders, num_classes)
        self.pooling = cfg.get('pooling', 'mean')
    
    def _build_partitioner(self, cfg):
        """Build partitioner if enabled, else None."""
        if cfg.get('enabled', False):
            return instantiate(cfg)
        return None
    
    def _build_codebook(self, cfg):
        """Build codebook if enabled, else None."""
        if cfg.get('enabled', False):
            return instantiate(cfg)
        return None
    
    def _build_decoder(self, cfg, num_classes):
        """Build decoder with auto-wired dimensions."""
        input_dim = self.encoder.get_output_dim()
        return instantiate(cfg, input_dim=input_dim, num_classes=num_classes)
    
    def forward(self, h_V, edge_index, h_E, seq=None, batch=None):
        """
        Forward pass: encoder → [partitioner] → [codebook] → decoder.
        
        Simple path (no partitioner/codebook):
            encoder → pooling → decoder
        """
        pass
    
    def _pool_nodes(self, node_features, batch):
        """Pool node features to graph level."""
        pass
    
    def compute_loss(self, logits, labels):
        """Compute classification loss."""
        pass
    
    def predict(self, h_V, edge_index, h_E, seq=None, batch=None):
        """Get class predictions."""
        pass
```

### 4. Configuration Files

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

**Create: `conf/partitioners/none.yaml`**
```yaml
enabled: false
```

**Create: `conf/codebooks/none.yaml`**
```yaml
enabled: false
```

**Create: `conf/decoders/mlp.yaml`**
```yaml
_target_: modules.decoders.mlp_decoder.MLPDecoder
hidden_multipliers: [4, 2]
drop_rate: 0.1
# input_dim and num_classes will be auto-wired by framework
```

**Update: `conf/develop.yaml`**
```yaml
defaults:
  - datasets: ec
  - encoders: gvp
  - partitioners: none  # Disabled for simple validation
  - codebooks: none     # Disabled for simple validation
  - decoders: mlp
  - _self_

pooling: mean  # Used when partitioner is disabled
```

## Validation Strategy

1. **Create stub implementations** - Methods with `pass` and docstrings
2. **Wire components via config** - Test Hydra instantiate pattern
3. **Verify structure** - Ensure imports work, no runtime errors on init
4. **Skip training** - Focus on framework structure, not functionality

## Files to Create

```
modules/
  __init__.py
  encoders/
    __init__.py
    base_encoder.py
    gvp_encoder.py (wrapper)
  decoders/
    __init__.py
    base_decoder.py
    mlp_decoder.py (stub)

conf/
  partitioners/none.yaml
  codebooks/none.yaml
  decoders/mlp.yaml
```

## Files to Update

- `bioblobs_framework.py` - Replace with modular orchestrator (stub methods)
- `conf/encoders/gvp.yaml` - Update `_target_` path
- `conf/develop.yaml` - Add component defaults

## Success Criteria

✅ Framework can be instantiated with configs
✅ Components are created via Hydra instantiate
✅ Simple forward path compiles (encoder → pool → decoder)
✅ No detailed implementation needed - stubs are sufficient