# Implementation Plan: MIL Auxiliary Head for BioBlobs

## Executive Summary

This document details the implementation plan for adding a **Multiple Instance Learning (MIL) Auxiliary Classification Head** to BioBlobs. The goal is to send stronger gradient signals to the partitioner by requiring individual blobs to be discriminative for classification, while retaining the attention-based importance scores for interpretability.

---

## 1. Problem Statement

### Current Architecture Limitations

```
node_features → Partitioner → cluster_features → Codebook → quant_clusters
                                    ↓
              GlobalClusterAttention(query=g, kv=clusters) → c_star, importance
                                    ↓
              FeatureWiseGateFusion: z = LN(g + β ⊙ proj(c_star))
                                    ↓
                              Classifier → logits
```

**Issues:**
1. **Gradient Bottleneck**: The gated fusion `z = LN(g + β * proj(c_star))` allows the model to suppress cluster contributions by learning `β → 0`
2. **Global Feature Shortcut**: The classifier can rely primarily on `g` (residue_pooled), making blob embeddings underutilized
3. **Indirect Supervision**: Partitioner only receives gradients through attention mechanism, not direct classification loss

### Desired Outcome
- Blobs should be individually discriminative for classification
- Importance scores should reflect blob relevance to the prediction
- Strong, direct gradient flow to the partitioner

---

## 2. Proposed Solution: MIL Auxiliary Head

### 2.1 Core Idea

Add an **auxiliary classification head** that operates on individual blob embeddings and aggregates predictions using attention-based importance weighting.

```
cluster_features [B, S, D] → BlobClassifier → blob_logits [B, S, C]
                                    ↓
              Importance-Weighted Aggregation (using cluster_importance)
                                    ↓
                         aux_logits [B, C] → L_aux
```

### 2.2 Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────────┐
│                        UPDATED BIOBLOBS FORWARD PASS                    │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  node_features ──→ Partitioner ──→ cluster_features [B, S, D]          │
│                                           │                             │
│                                           ├──→ Codebook ──→ quant_clusters
│                                           │                             │
│                                           ▼                             │
│  residue_pooled ──→ GlobalClusterAttention(g, C) ──→ c_star, importance│
│       │                                                    │            │
│       │                                                    │            │
│       ▼                                                    ▼            │
│  ┌─────────────────┐                         ┌─────────────────────┐   │
│  │ PRIMARY PATH    │                         │ AUXILIARY PATH (NEW)│   │
│  │                 │                         │                     │   │
│  │ FeatureWise     │                         │ BlobClassifier      │   │
│  │ GateFusion      │                         │ [B,S,D] → [B,S,C]   │   │
│  │ z = LN(g + β*c) │                         │                     │   │
│  │       │         │                         │         │           │   │
│  │       ▼         │                         │         ▼           │   │
│  │  Classifier     │                         │ ImportanceWeighted  │   │
│  │  logits [B,C]   │                         │ Aggregation         │   │
│  │       │         │                         │ aux_logits [B,C]    │   │
│  └───────│─────────┘                         └─────────│───────────┘   │
│          │                                             │               │
│          ▼                                             ▼               │
│       L_cls                                         L_aux              │
│          │                                             │               │
│          └──────────────────┬──────────────────────────┘               │
│                             ▼                                          │
│                   L_total = L_cls + λ_aux * L_aux + L_vq + ...         │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Detailed Implementation Plan

### 3.1 New Components in `BioBlobsModel`

#### 3.1.1 Blob Classifier Head

**File**: `bioblobs_model.py`

```python
# In __init__:
self.blob_classifier = nn.Sequential(
    nn.Linear(ns, ns),
    nn.ReLU(inplace=True),
    nn.Dropout(drop_rate),
    nn.Linear(ns, num_classes)
)

# Loss weight (new hyperparameter)
self.lambda_aux = lambda_aux  # e.g., 0.5
```

**Design choices:**
- 2-layer MLP for sufficient capacity
- Same hidden dimension `ns` to keep parameter count low
- Dropout for regularization
- Direct classification to `num_classes`

#### 3.1.2 Importance-Weighted Aggregation Function

**File**: `bioblobs_model.py`

```python
def _importance_weighted_aggregate(
    self,
    blob_logits: torch.Tensor,      # [B, S, C]
    importance: torch.Tensor,        # [B, S]
    mask: torch.Tensor               # [B, S] bool
) -> torch.Tensor:
    """
    Aggregate blob-level logits using importance weights.
    
    Args:
        blob_logits: Per-blob classification logits [B, S, num_classes]
        importance: Attention-based importance scores [B, S]
        mask: Valid cluster mask [B, S]
    
    Returns:
        aggregated_logits: [B, num_classes]
    """
    # Mask invalid clusters
    importance_masked = importance * mask.float()
    
    # Renormalize importance to sum to 1 over valid clusters
    importance_normalized = importance_masked / (
        importance_masked.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    )
    
    # Weighted sum of blob logits
    # [B, S, 1] * [B, S, C] → sum over S → [B, C]
    aggregated = (importance_normalized.unsqueeze(-1) * blob_logits).sum(dim=1)
    
    return aggregated
```

### 3.2 Updated Forward Pass

**File**: `bioblobs_model.py`

```python
def forward(
    self,
    h_V: Tuple[torch.Tensor, torch.Tensor],
    edge_index: torch.Tensor,
    h_E: Tuple[torch.Tensor, torch.Tensor],
    seq: Optional[torch.Tensor] = None,
    batch: Optional[torch.Tensor] = None,
    return_importance: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, dict]:
    
    # ... existing code up to cluster_features ...
    
    # Apply partitioner
    cluster_features, assignment_matrix = self.partitioner(
        dense_x, None, mask,
        edge_index=edge_index, batch_vec=batch, dense_index=dense_index,
    )
    cluster_valid_mask = assignment_matrix.sum(dim=1) > 0  # [B, S]
    
    # Codebook quantization
    quant_clusters, code_indices, vq_loss, vq_info = self.codebook(
        cluster_features, mask=cluster_valid_mask
    )
    
    # Global residue pooling
    residue_pooled = self._pool_nodes(node_features, batch)  # [B, D]
    
    # Choose features for attention (quantized or original)
    C = quant_clusters if self.use_quantized_for_classification else cluster_features
    
    # Global-to-cluster attention
    c_star, cluster_importance, attn = self.global_cluster_attn(
        residue_pooled, C, cluster_valid_mask
    )  # c_star: [B, D], cluster_importance: [B, S]
    
    # ==================== PRIMARY CLASSIFICATION ====================
    # Feature-wise gated fusion (existing)
    fused_cluster, _beta = self.fw_gate(residue_pooled, c_star)
    logits = self.classifier(fused_cluster)  # [B, num_classes]
    
    # ==================== AUXILIARY BLOB CLASSIFICATION (NEW) ====================
    # Per-blob classification
    blob_logits = self.blob_classifier(cluster_features)  # [B, S, num_classes]
    
    # Mask invalid clusters (set to large negative for softmax stability)
    blob_logits_masked = blob_logits.masked_fill(
        ~cluster_valid_mask.unsqueeze(-1), -1e9
    )
    
    # Importance-weighted aggregation
    aux_logits = self._importance_weighted_aggregate(
        blob_logits_masked, cluster_importance, cluster_valid_mask
    )  # [B, num_classes]
    
    # ==================== EXTRA OUTPUT ====================
    p_gk = self.codebook.differentiable_presence(
        cluster_features, cluster_valid_mask, temperature=self.psc_temp
    )
    
    extra = {
        "vq_loss": vq_loss,
        "vq_info": vq_info,
        "code_indices": code_indices,
        "presence": p_gk,
        # NEW auxiliary outputs
        "aux_logits": aux_logits,
        "blob_logits": blob_logits_masked,
        "cluster_importance": cluster_importance,
    }
    
    if return_importance:
        return logits, assignment_matrix, extra, cluster_importance
    return logits, assignment_matrix, extra
```

### 3.3 Updated Loss Computation

**File**: `bioblobs_model.py`

```python
def compute_total_loss(
    self, logits: torch.Tensor, labels: torch.Tensor, extra: dict
) -> Tuple[torch.Tensor, dict]:
    """
    Compute total loss with auxiliary MIL head.
    """
    # Primary classification loss
    L_cls = F.cross_entropy(logits, labels)
    
    # Auxiliary MIL classification loss (NEW)
    aux_logits = extra.get("aux_logits")
    if aux_logits is not None:
        L_aux = F.cross_entropy(aux_logits, labels)
    else:
        L_aux = torch.tensor(0.0, device=logits.device)
    
    # VQ loss
    L_vq = extra["vq_loss"]
    
    # PSC coverage loss
    p_gk = extra["presence"].clamp(0, 1)
    coverage = 1.0 - torch.prod(1.0 - p_gk, dim=-1)
    L_psc = -coverage.mean()
    
    # Cardinality loss from partitioner
    L_card = self.partitioner.get_cardinality_loss()
    
    # Total loss
    total = (
        L_cls
        + self.lambda_aux * L_aux      # NEW
        + self.lambda_vq * L_vq
        + self.lambda_psc * L_psc
        + self.lambda_card * L_card
    )
    
    metrics = {
        "loss/total": float(total.detach().cpu()),
        "loss/cls": float(L_cls.detach().cpu()),
        "loss/aux": float(L_aux.detach().cpu()),  # NEW
        "loss/vq": float(L_vq.detach().cpu()),
        "loss/psc": float(L_psc.detach().cpu()),
        "loss/card": float(L_card.detach().cpu()),
    }
    
    return total, metrics
```

---

## 4. Updates to Training Modules

### 4.1 `MultiStageBioBlobsLightning` Updates

**File**: `utils/train_w_codebook.py`

#### 4.1.1 Constructor Changes

```python
def __init__(self, model_cfg, train_cfg, num_classes):
    super().__init__()
    # ... existing code ...
    
    # Create model with new lambda_aux parameter
    self.model = BioBlobsModel(
        # ... existing params ...
        lambda_aux=model_cfg.get("lambda_aux", 0.5),  # NEW
    )
```

#### 4.1.2 Training Step Changes

```python
def training_step(self, batch, batch_idx):
    # ... existing forward pass code ...
    
    if self.bypass_codebook:
        logits, assignment_matrix, extra = self._forward_bypass_codebook(...)
    else:
        logits, assignment_matrix, extra = self.model(...)
    
    # Primary classification loss
    ce_loss = self.criterion(logits, batch.y)
    
    # Auxiliary loss (NEW)
    aux_logits = extra.get("aux_logits")
    if aux_logits is not None and not self.bypass_codebook:
        aux_loss = self.criterion(aux_logits, batch.y)
    else:
        aux_loss = torch.tensor(0.0, device=logits.device)
    
    # VQ loss
    vq_loss = extra.get("vq_loss", 0.0)
    
    # Total loss
    lambda_aux = self.current_loss_weights.get("lambda_aux", 0.5)
    total_loss = ce_loss + lambda_aux * aux_loss + vq_loss
    
    # Logging
    batch_size = batch.y.size(0)
    self.log("train_loss", total_loss, ...)
    self.log("train_ce_loss", ce_loss, ...)
    self.log("train_aux_loss", aux_loss, ...)  # NEW
    self.log("train_vq_loss", vq_loss, ...)
    
    # Log auxiliary accuracy (NEW)
    if aux_logits is not None:
        aux_preds = torch.argmax(aux_logits, dim=1)
        aux_acc = (aux_preds == batch.y).float().mean()
        self.log("train_aux_acc", aux_acc, ...)
    
    return total_loss
```

#### 4.1.3 Bypass Codebook Mode

For Stage 0 (baseline training), we need to also compute auxiliary outputs:

```python
def _forward_bypass_codebook(self, h_V, edge_index, h_E, seq, batch):
    # ... existing code until cluster_features ...
    
    # Global-to-cluster attention
    c_star, cluster_importance, _ = self.model.global_cluster_attn(
        residue_pooled, cluster_features, cluster_valid_mask
    )
    
    # Feature-wise gated fusion
    fused_cluster, _beta = self.model.fw_gate(residue_pooled, c_star)
    
    # Primary classification
    logits = self.model.classifier(fused_cluster)
    
    # ==================== AUXILIARY PATH (NEW) ====================
    blob_logits = self.model.blob_classifier(cluster_features)
    blob_logits_masked = blob_logits.masked_fill(
        ~cluster_valid_mask.unsqueeze(-1), -1e9
    )
    aux_logits = self.model._importance_weighted_aggregate(
        blob_logits_masked, cluster_importance, cluster_valid_mask
    )
    
    extra = {
        "vq_loss": torch.tensor(0.0, device=logits.device),
        "vq_info": {...},
        "code_indices": torch.zeros(...),
        "presence": torch.zeros(...),
        # NEW
        "aux_logits": aux_logits,
        "blob_logits": blob_logits_masked,
        "cluster_importance": cluster_importance,
    }
    
    return logits, assignment_matrix, extra
```

---

## 5. Configuration Updates

### 5.1 Model Configuration

**File**: `configs/model/*.yaml`

```yaml
model:
  # ... existing params ...
  
  # Auxiliary MIL head parameters (NEW)
  lambda_aux: 0.5           # Weight for auxiliary loss
  aux_hidden_dim: null      # If null, uses node_h_dim[0]
```

### 5.2 Stage Configuration

**File**: `configs/train/*.yaml`

```yaml
train:
  stage0:
    name: "baseline"
    epochs: 50
    lr: 1e-3
    loss_weights:
      lambda_vq: 0.0
      lambda_ent: 0.0
      lambda_psc: 0.0
      lambda_aux: 0.3        # Lower aux weight during baseline (NEW)
  
  stage1:
    name: "joint-fine-tuning"
    epochs: 100
    lr: 5e-4
    loss_weights:
      lambda_vq: 1.0
      lambda_ent: 0.0
      lambda_psc: 0.01
      lambda_aux: 0.5        # Full aux weight during fine-tuning (NEW)
    
    # Optional: ramp auxiliary loss
    loss_ramp:
      enabled: true
      initial_weights:
        lambda_aux: 0.2
      final_weights:
        lambda_aux: 0.7
      ramp_epochs: 30
```

---

## 6. Loss Weight Scheduling (Optional Enhancement)

### 6.1 Auxiliary Loss Ramping

Add to `LossWeightScheduler` to gradually increase auxiliary loss influence:

```python
# In utils/loss_schedulers.py

class LossWeightScheduler:
    def __init__(self, initial_weights, final_weights, ramp_epochs):
        self.initial = initial_weights
        self.final = final_weights
        self.ramp_epochs = ramp_epochs
    
    def get_weights(self, epoch):
        if epoch >= self.ramp_epochs:
            return self.final
        
        alpha = epoch / self.ramp_epochs
        weights = {}
        for key in self.final:
            init_val = self.initial.get(key, 0.0)
            final_val = self.final.get(key, 0.0)
            weights[key] = init_val + alpha * (final_val - init_val)
        return weights
```

---

## 7. Validation and Testing Updates

### 7.1 Validation Step

```python
def validation_step(self, batch, batch_idx):
    # ... forward pass ...
    
    # Primary metrics
    ce_loss = self.criterion(logits, batch.y)
    preds = torch.argmax(logits, dim=1)
    acc = (preds == batch.y).float().mean()
    
    # Auxiliary metrics (NEW)
    aux_logits = extra.get("aux_logits")
    if aux_logits is not None:
        aux_loss = self.criterion(aux_logits, batch.y)
        aux_preds = torch.argmax(aux_logits, dim=1)
        aux_acc = (aux_preds == batch.y).float().mean()
        
        self.log("val_aux_loss", aux_loss, ...)
        self.log("val_aux_acc", aux_acc, ...)
    
    # Agreement between primary and auxiliary predictions (NEW)
    if aux_logits is not None:
        agreement = (preds == aux_preds).float().mean()
        self.log("val_pred_agreement", agreement, ...)
```

---

## 8. Interpretability Enhancements

### 8.1 Per-Blob Confidence Scores

With the auxiliary head, we can now compute interpretable confidence scores:

```python
def get_blob_interpretability(self, cluster_features, cluster_importance, labels):
    """
    Compute per-blob interpretability metrics.
    
    Returns:
        blob_confidence: How confident each blob is about the true class [B, S]
        blob_contribution: How much each blob contributed to correct prediction [B, S]
    """
    blob_logits = self.blob_classifier(cluster_features)  # [B, S, C]
    blob_probs = F.softmax(blob_logits, dim=-1)  # [B, S, C]
    
    # Confidence for true class
    labels_expanded = labels.view(-1, 1, 1).expand(-1, blob_probs.size(1), 1)
    blob_confidence = blob_probs.gather(dim=-1, index=labels_expanded).squeeze(-1)  # [B, S]
    
    # Contribution = importance × confidence
    blob_contribution = cluster_importance * blob_confidence  # [B, S]
    
    return blob_confidence, blob_contribution
```

---

## 9. Implementation Checklist

### Phase 1: Core Implementation
- [ ] Add `blob_classifier` to `BioBlobsModel.__init__`
- [ ] Add `_importance_weighted_aggregate` method
- [ ] Update `BioBlobsModel.forward` to compute auxiliary outputs
- [ ] Update `compute_total_loss` with auxiliary loss

### Phase 2: Training Module Updates
- [ ] Update `MultiStageBioBlobsLightning.__init__` for new config
- [ ] Update `training_step` with auxiliary loss computation
- [ ] Update `_forward_bypass_codebook` for Stage 0 compatibility
- [ ] Update `validation_step` and `test_step`
- [ ] Add auxiliary metrics logging

### Phase 3: Configuration
- [ ] Add `lambda_aux` to model config
- [ ] Update stage loss weights in train config
- [ ] Add optional loss ramping for `lambda_aux`

### Phase 4: Testing & Validation
- [ ] Unit test auxiliary head forward pass
- [ ] Verify gradient flow to partitioner
- [ ] Run ablation: with/without auxiliary loss
- [ ] Compare importance scores before/after

---

## 10. Expected Benefits

1. **Stronger Gradients to Partitioner**: Direct classification loss on blob features
2. **Preserved Importance Scores**: Using existing attention mechanism for aggregation
3. **Enhanced Interpretability**: Per-blob confidence and contribution scores
4. **Flexible Training**: Can adjust auxiliary loss weight per stage
5. **Backward Compatible**: Auxiliary loss can be disabled by setting `lambda_aux=0`

---

## 11. Potential Concerns & Mitigations

| Concern | Mitigation |
|---------|------------|
| Auxiliary head may dominate training | Use lower `lambda_aux` (0.3-0.5) initially |
| Over-regularization of partitioner | Monitor partitioner metrics (cluster size, count) |
| Increased memory usage | Blob classifier is small (2-layer MLP) |
| Disagreement between primary/aux predictions | Log agreement metric; investigate if persistent |

---

## 12. Files to Modify

| File | Changes |
|------|---------|
| `bioblobs_model.py` | Add blob classifier, update forward, update loss |
| `utils/train_w_codebook.py` | Update training/validation steps, bypass mode |
| `utils/train_w_codebook_multilabel.py` | Same updates for multi-label variant |
| `configs/model/*.yaml` | Add `lambda_aux` parameter |
| `configs/train/*.yaml` | Add auxiliary loss weights per stage |
| `utils/loss_schedulers.py` | Ensure `lambda_aux` is supported in ramping |

---

*Document Version: 1.0*
*Created: December 2024*

