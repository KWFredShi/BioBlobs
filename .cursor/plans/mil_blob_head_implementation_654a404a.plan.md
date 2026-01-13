---
name: MIL Blob Head Implementation
overview: Create an attention-based Multiple Instance Learning (MIL) head to replace GlobalClusterAttention, with a standalone Python module and interactive testing notebook.
todos:
  - id: create_mil_module
    content: Create development/mil_blob_head.py with AttentionMILHead class
    status: completed
  - id: implement_forward_pass
    content: Implement forward method with instance scoring, attention, and aggregation
    status: completed
    dependencies:
      - create_mil_module
  - id: add_interpretability
    content: Add methods for extracting and ranking blob importance scores
    status: completed
    dependencies:
      - implement_forward_pass
  - id: create_test_notebook
    content: Create development/MIL_blob_head.ipynb with test cells
    status: completed
    dependencies:
      - create_mil_module
  - id: add_visualization_tests
    content: Add attention visualization and comparison experiments to notebook
    status: completed
    dependencies:
      - create_test_notebook
      - add_interpretability
---

# MIL Blob Head Implementation Plan

## Overview

Implement an attention-based Multiple Instance Learning (MIL) head that treats protein blobs as instances in a bag, learning to aggregate blob-level evidence for protein function prediction with interpretable attention weights.

## Architecture Design

```mermaid
flowchart TD
    BlobEmb["Blob Embeddings<br/>[B, K, D]"] --> InstanceScore["Instance Scoring φ<br/>Linear(D, D)"]
    InstanceScore --> Features["Instance Features u_k<br/>[B, K, D]"]
    
    BlobEmb --> AttentionGate["Attention Gate a<br/>Linear(D, 1)"]
    AttentionGate --> RawScores["Raw Scores<br/>[B, K, 1]"]
    RawScores --> Mask["Apply Mask<br/>(handle variable K)"]
    Mask --> AttentionWeights["Softmax → α_k<br/>[B, K]"]
    
    AttentionWeights --> WeightedSum["Weighted Sum<br/>z = Σ α_k * u_k"]
    Features --> WeightedSum
    
    WeightedSum --> BagRepresentation["Bag Representation z<br/>[B, D]"]
    BagRepresentation --> Classifier["Classifier W<br/>Linear(D, num_classes)"]
    Classifier --> Predictions["Logits & Predictions<br/>[B, num_classes]"]
    
    AttentionWeights --> Interpretability["Interpretability Output<br/>rank blobs by importance"]
```

## Implementation Details

### 1. Create MIL Module: `development/mil_blob_head.py`

**Core Components:**

- **`AttentionMILHead`** class with:
  - **Instance scoring network** φ: Simple linear projection `[D] → [D]`
  - **Attention gate** a: Linear layer `[D] → [1]` for computing attention logits
  - **Classifier** W: Linear layer `[D] → [num_classes]`
  - Proper mask handling for variable-length blob sequences

**Key Methods:**

- `forward(blob_embeddings, mask)`:
  - Input: `[B, K, D]` blob features + `[B, K]` boolean mask
  - Output: logits `[B, num_classes]`, attention weights `[B, K]`
- `get_instance_predictions()`: Optional method for per-blob analysis

**Design Choices:**

- Simple linear instance scorer (as requested)
- Softmax attention over valid blobs (masked)
- Return attention weights for interpretability
- Support batched variable-length sequences

**Default Hyperparameters:**

- `embedding_dim=100` (matches BioBlobs node_h_dim)
- `num_classes=2` (configurable)
- `dropout=0.1`

### 2. Create Test Notebook: `development/MIL_blob_head.ipynb`

**Test Coverage:**

**Cell 1: Setup & Imports**

- Import PyTorch, numpy, matplotlib
- Import the MIL module
- Set random seed

**Cell 2: Synthetic Data Generation**

- Create batch of blob embeddings with varying K (e.g., K ∈ [1, 5])
- Generate appropriate masks
- Create dummy labels

**Cell 3: Model Initialization**

- Instantiate `AttentionMILHead`
- Print architecture summary
- Count parameters

**Cell 4: Forward Pass Test**

- Run forward pass
- Check output shapes
- Verify mask handling (padded blobs get 0 attention)

**Cell 5: Attention Visualization**

- Plot attention weights for sample proteins
- Bar charts showing blob importance
- Compare proteins with different K values

**Cell 6: Gradient Flow Test**

- Compute loss
- Run backward pass
- Verify gradients exist for all parameters

**Cell 7: Edge Cases**

- Single blob per protein (K=1)
- All blobs masked except one
- Batch size variations

## Files to Create

1. **[development/mil_blob_head.py](development/mil_blob_head.py)** (~150-200 lines)

   - `AttentionMILHead` class
   - Helper functions for mask handling
   - Docstrings with mathematical notation

2. **[development/MIL_blob_head.ipynb](development/MIL_blob_head.ipynb)** (8 cells)

   - Interactive tests and visualizations
   - Clear markdown explanations
   - Reproducible experiments

## Key Differences from GlobalClusterAttention

| Aspect | GlobalClusterAttention | MIL Blob Head |

|--------|------------------------|---------------|

| **Query** | Global embedding g [B, D] | Implicit (from blob features) |

| **Mechanism** | Query-key-value attention | Attention-based pooling |

| **Fusion** | Gated fusion with global | Direct aggregation |

| **Output** | Fused representation | Bag-level prediction |

| **Complexity** | Multi-head, separate K/V/Q | Single attention gate |

## Testing Strategy

1. **Shape verification**: Ensure all tensors have correct dimensions
2. **Mask correctness**: Padded positions should have zero attention
3. **Normalization**: Attention weights sum to 1.0 over valid blobs
4. **Gradient flow**: All learnable parameters receive gradients
5. **Interpretability**: Attention weights are meaningful and visualizable

## Success Criteria

- Forward pass works with variable K
- Attention weights are properly masked and normalized
- Gradients flow correctly through all components
- Notebook demonstrates clear input/output behavior
- Code is modular and ready for integration into BioBlobs pipeline