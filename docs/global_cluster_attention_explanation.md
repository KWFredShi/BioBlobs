# Global-Cluster Integration via Attention Mechanism

## Overview

After partitioning residues into clusters and applying codebook quantization, **GlobalClusterAttention** integrates two complementary representations to make the final prediction:
- **Global embedding** `g`: A residue-pooled summary of the entire protein
- **Cluster embeddings** `C`: A set of local structural motifs (blobs) discovered by the partitioner

This document explains how these representations are combined to produce the final classification.

---

## 1. Input Representations

### 1.1 Global Embedding (`g`)
```
residue_features [N, D] → global_pooling(batch) → g [B, D]
```

**What it is**: A single vector per protein obtained by pooling all residue embeddings (mean/sum pooling).

**What it captures**: 
- Overall protein composition
- Global structural statistics
- Aggregate sequence information

**Limitation**: Lacks spatial locality—all residues are treated equally regardless of structural significance.

---

### 1.2 Cluster Embeddings (`C`)

```
residue_features [N, D] → Partitioner → cluster_features [B, S, D]
                                              ↓
                                         Codebook (optional)
                                              ↓
                                    quantized_clusters [B, S, D]
```

**What they are**: A set of `S` local feature vectors per protein, where each vector represents a distinct structural region (blob).

**What they capture**:
- Local structural motifs (e.g., active sites, binding pockets)
- Spatially coherent sub-regions
- Discrete structural patterns (after codebook quantization)

**Key property**: Variable number of meaningful clusters per protein; padded clusters are masked out.

---

## 2. GlobalClusterAttention: Query-Driven Pooling

### 2.1 Architecture

```python
class GlobalClusterAttention(nn.Module):
    def __init__(self, dim, heads=4, temperature=1.0):
        self.q = nn.Linear(dim, dim, bias=False)  # Query from global
        self.k = nn.Linear(dim, dim, bias=False)  # Keys from clusters
        self.v = nn.Linear(dim, dim, bias=False)  # Values from clusters
        self.out = nn.Linear(dim, dim, bias=False)
```

### 2.2 Forward Pass

**Input**:
- `g`: Global embedding `[B, D]`
- `C`: Cluster features `[B, S, D]` (from partitioner or codebook)
- `mask`: Valid cluster mask `[B, S]` (boolean)

**Output**:
- `c_star`: Attention-pooled cluster summary `[B, D]`
- `importance`: Per-cluster importance scores `[B, S]`

**Computation**:

```python
# 1. Multi-head attention projections
q = self.q(g).view(B, H, d)                    # [B, H, d] - single query per protein
k = self.k(C).view(B, S, H, d).transpose(1,2)  # [B, H, S, d] - keys from clusters
v = self.v(C).view(B, S, H, d).transpose(1,2)  # [B, H, S, d] - values from clusters

# 2. Scaled dot-product attention scores
scores = (q.unsqueeze(2) * k).sum(-1) / scale  # [B, H, S]
scores = scores.masked_fill(~mask.unsqueeze(1), -1e9)  # Mask invalid clusters

# 3. Softmax normalization → attention weights
attn = softmax(scores, dim=-1)                 # [B, H, S]

# 4. Weighted aggregation of cluster values
c_star = (attn.unsqueeze(-1) * v).sum(2)       # [B, H, d] → reshape → [B, D]
c_star = self.out(c_star)                      # Final projection

# 5. Average attention weights over heads → importance scores
importance = attn.mean(1)                      # [B, S]
```

### 2.3 Key Mechanism

**Single-query attention**: 
- The global embedding `g` acts as a **query** that "asks" the clusters: *"Which of you are relevant for this protein's function?"*
- Unlike self-attention between clusters, this is **global-to-local attention**
- Only valid clusters (non-masked) participate in the attention computation

**Output interpretation**:
- `c_star`: A weighted combination of cluster features, emphasizing functionally important blobs
- `importance`: Interpretable scores indicating which clusters matter most for classification

---

## 3. Fusion: Combining Global and Cluster Information

### 3.1 Feature-Wise Gated Fusion

After obtaining `c_star` from attention, we fuse it with the original global embedding `g`:

```python
class FeatureWiseGateFusion(nn.Module):
    def forward(self, g, c_star):
        # Compute feature-wise gate: β ∈ [0,1]^D
        beta = sigmoid(MLP([g; c_star]))        # [B, D]
        
        # Gated residual fusion
        fused = LayerNorm(g + beta ⊙ proj(c_star))  # [B, D]
        return fused, beta
```

**Intuition**:
- **`g`**: Provides a stable baseline representation (residual connection)
- **`beta ⊙ proj(c_star)`**: Adds cluster-specific refinements, modulated per feature dimension
- **`beta` values**: Learned gates that control how much cluster information to incorporate

**Why gating?**: Allows the model to adaptively weight cluster contributions—important for proteins where global features suffice, or where clusters dominate.

### 3.2 Final Classification

```python
fused = fw_gate(g, c_star)           # [B, D]
logits = classifier(fused)           # [B, num_classes]
```

The fused representation is passed through a final MLP classifier to produce class logits.

---

## 4. Information Flow: Global vs. Cluster Pathways

```
┌───────────────────────────────────────────────────────────────────┐
│                        BIOBLOBS FORWARD PASS                      │
├───────────────────────────────────────────────────────────────────┤
│                                                                   │
│  Residue Features [N, D]                                          │
│         │                                                         │
│         ├─────────────────┬─────────────────────────┐            │
│         │                 │                         │            │
│         ▼                 ▼                         ▼            │
│   Global Path        Cluster Path            (skip for now)      │
│   ┌─────────┐       ┌──────────────┐                            │
│   │ Pooling │       │ Partitioner  │                            │
│   │         │       │ [N,D]→[B,S,D]│                            │
│   └────┬────┘       └──────┬───────┘                            │
│        │                   │                                     │
│        │                   ▼                                     │
│        │            ┌──────────────┐                            │
│        │            │  Codebook    │ (optional)                 │
│        │            │  Quantize    │                            │
│        │            └──────┬───────┘                            │
│        │                   │                                     │
│        │         Cluster Features C [B,S,D]                     │
│        │                   │                                     │
│        │                   │                                     │
│     g [B,D]                │                                     │
│        │                   │                                     │
│        └─────────┬─────────┘                                     │
│                  │                                               │
│                  ▼                                               │
│       ┌─────────────────────────┐                               │
│       │ GlobalClusterAttention  │                               │
│       │  Query: g               │                               │
│       │  Keys/Values: C         │                               │
│       │                         │                               │
│       │  Output: c_star, imp    │                               │
│       └────────────┬────────────┘                               │
│                    │                                             │
│              c_star [B,D]                                        │
│                    │                                             │
│        ┌───────────┴──────────┐                                 │
│        │                      │                                 │
│     g [B,D]              c_star [B,D]                           │
│        │                      │                                 │
│        └──────────┬───────────┘                                 │
│                   │                                             │
│                   ▼                                             │
│        ┌─────────────────────┐                                 │
│        │ FeatureWiseGate     │                                 │
│        │ fused = LN(g + β⊙c) │                                 │
│        └──────────┬──────────┘                                 │
│                   │                                             │
│              fused [B,D]                                        │
│                   │                                             │
│                   ▼                                             │
│          ┌────────────────┐                                    │
│          │   Classifier   │                                    │
│          └────────┬───────┘                                    │
│                   │                                             │
│              logits [B,C]                                       │
│                   │                                             │
│                   ▼                                             │
│            Prediction / Loss                                    │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

---

## 5. Why This Design?

### 5.1 Addressing Complementary Weaknesses

| Representation | Strengths | Weaknesses |
|----------------|-----------|------------|
| **Global (`g`)** | Stable, always available | Lacks spatial specificity |
| **Clusters (`C`)** | Captures local motifs | Variable quality, may miss global context |

**GlobalClusterAttention** allows the model to:
- Use `g` as a reliable baseline
- Selectively incorporate cluster information when it's informative
- Dynamically weight clusters based on relevance (via `importance`)

### 5.2 Interpretability Benefits

**Importance scores** provide biological interpretability:
- High-importance clusters → functionally relevant structural regions
- Can be visualized on protein structures to identify active sites, binding pockets, etc.
- Enables post-hoc analysis: "Which blobs contributed to this prediction?"

### 5.3 Gradient Flow

**Direct supervision path**:
```
Loss → Classifier → fused → c_star → GlobalClusterAttention → C → Partitioner
```

The attention mechanism provides differentiable gradients to the partitioner, encouraging it to:
- Create clusters that are discriminative for the task
- Assign high importance to functionally relevant regions
- Learn interpretable structural decompositions

---

## 6. Training Considerations

### 6.1 Stage 0: Bypass Codebook

In the baseline stage, clusters are used directly without quantization:
```python
c_star, importance, _ = global_cluster_attn(
    g, cluster_features, mask  # Use raw cluster features
)
```

**Purpose**: Train the partitioner to create meaningful clusters before adding codebook complexity.

### 6.2 Stage 1: Joint Fine-Tuning

After codebook is enabled:
```python
quant_clusters = codebook(cluster_features, mask)
c_star, importance, _ = global_cluster_attn(
    g, quant_clusters, mask  # Use quantized clusters
)
```

**Purpose**: Refine both partitioner and codebook jointly while maintaining classification performance.

---

## 7. Auxiliary MIL Head (Optional Enhancement)

To strengthen gradients to the partitioner, an auxiliary classification head operates directly on clusters:

```python
# Per-blob classification
blob_logits = blob_classifier(C)           # [B, S, num_classes]

# Aggregate using importance weights
aux_logits = (importance.unsqueeze(-1) * blob_logits).sum(1)  # [B, num_classes]

# Auxiliary loss
L_aux = CrossEntropy(aux_logits, labels)
```

**Benefit**: Each cluster receives direct classification loss, ensuring blobs are individually discriminative.

---

## 8. Summary

**GlobalClusterAttention** serves as a bridge between global and local protein representations:

1. **Input**: Global embedding `g` and cluster features `C`
2. **Mechanism**: Query-key-value attention where `g` queries clusters
3. **Output**: 
   - `c_star`: Importance-weighted cluster summary
   - `importance`: Interpretable cluster relevance scores
4. **Fusion**: Gated combination of `g` and `c_star` via feature-wise modulation
5. **Prediction**: Fused representation → Classifier → Logits

This design enables:
- ✅ Effective integration of global and local information
- ✅ Interpretable importance scores for structural analysis
- ✅ Flexible training with or without codebook quantization
- ✅ Strong gradient signals to the partitioner for learning meaningful blobs

---

*Created: January 2026*
*Related Documentation: `MIL_auxiliary_head_plan.md`, `dataset_preprocessing_workflow.md`*
