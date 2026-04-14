# Instance-Level MIL Decoder Spec

## Motivation

The current MIL decoder uses the **embedding-level** paradigm (Ilse et al., 2018):
attention-weighted aggregation of blob embeddings → bag-level classifier. This allows
diffuse, seed-dependent blob solutions — different random seeds produce different blob
decompositions because the attention can spread weight across arbitrary blobs and still
get the right answer. **Blob consistency across seeds is low.**

We switch to the **instance-level** paradigm: classify each blob independently, then
aggregate predictions via max. This forces each blob to be a self-sufficient classifier,
regularizing blob formation and improving cross-seed consistency.

## Architecture

### Forward pass (single protein, K blobs, C classes)

```
blob_features: [B, K, D]          # from partitioner (padded)

Step 1: Per-blob classification
    blob_logits = classifier(blob_features)       # [B, K, C]

Step 2: Commit each blob to a class (differentiable via Gumbel-Softmax)
    blob_onehot = GumbelSoftmax(blob_logits, τ)   # [B, K, C]  ≈ one-hot

Step 3: Convert to class numbers
    class_indices = [0, 1, 2, ..., C-1]            # [C]
    blob_class = blob_onehot @ class_indices        # [B, K]  scalar per blob

Step 4: Pick the max class across blobs (differentiable via LogSumExp)
    protein_class = (1/τ_lse) * log(Σ_k exp(τ_lse * blob_class[k]))   # [B]
```

The protein prediction is a scalar ≈ an integer class label.

### Why max-of-class-numbers works

The class-to-integer mapping is arbitrary, but the max constraint forces the model
to ensure **no blob predicts a class index higher than the true class**. This creates
a hard coordination constraint: all K blobs must agree (or stay below), which is the
consistency mechanism. The model adapts to whatever ordering is given.

### Loss

```
L = L_pred + λ_entropy * L_entropy

L_pred:     regression loss (e.g., MSE or L1) between protein_class and true class index
L_entropy:  mean per-blob entropy of softmax(blob_logits), penalizes indecisive blobs
```

The entropy penalty gives gradient to ALL blobs every step (not just the LSE winner),
preventing gradient starvation in the partitioner.

### Hyperparameters

| Parameter       | Description                                    | Default |
|-----------------|------------------------------------------------|---------|
| `tau_gumbel`    | Gumbel-Softmax temperature (lower = harder)    | 1.0     |
| `tau_lse`       | LogSumExp temperature (higher = harder max)     | 1.0     |
| `lambda_entropy`| Entropy penalty weight                          | 0.1     |
| `dropout`       | Dropout in per-blob classifier                  | 0.1     |

Temperature annealing (optional): anneal `tau_gumbel` down and `tau_lse` up over
training to move from soft → hard commitments.

## Files to change

### New file: `bioblobs/modules/decoders/instance_mil_decoder.py`

New decoder class `InstanceMILDecoder(nn.Module)`:
- Per-blob classifier: `nn.Linear(input_dim, num_classes)` (or small MLP)
- `forward(batch_data)` → `(protein_class_pred, extra)`
  - `extra` contains: `blob_logits`, `blob_onehot`, `blob_class_numbers`,
    `blob_entropy`, `entropy_loss`
- Reuses `MILDecoder._prepare_mil_batch()` for padding/masking
- Handles `blob_seed_valid_per_graph` mask from BioBlobsPartitioner

### New file: `conf/decoders/instance_mil.yaml`

```yaml
_target_: bioblobs.modules.decoders.instance_mil_decoder.InstanceMILDecoder
dropout: 0.1
tau_gumbel: 1.0
tau_lse: 1.0
lambda_entropy: 0.1
num_blobs_per_protein: null
```

### Modify: `bioblobs_framework.py`

- Add `InstanceMILDecoder` to the decoder type checks alongside `MILDecoder`
  (both are partitioner-dependent decoders that handle blob features directly)
- Update `_is_mil_decoder()` or add `_is_instance_mil_decoder()`
- Update `DEFAULT_MIL_DECODER_CFG` or add a separate default for instance MIL

### Modify: `bioblobs/modules/pipeline_ops.py`

- `DecoderOp.__call__`: handle `InstanceMILDecoder` similarly to `MILDecoder`
  (receives `batch_data` with `blob_features`/`blob_batch`, not `graph_features`)

### Modify: `bioblobs/training/train.py`

- `BioBlobsLightningModule._compute_task_loss()`: when using instance-level MIL,
  compute the prediction loss (MSE/L1 on protein_class vs true class index) instead
  of standard CE
- Add entropy loss from `extra['entropy_loss']` to total loss
- `_accumulate_epoch_outputs()`: handle scalar predictions (convert back to class
  index via rounding for metric computation)
- `_log_epoch_metrics()`: accuracy = (round(protein_class) == true_class).mean()

### New config: `conf/config_instance_mil.yaml`

Top-level config composing:
```yaml
defaults:
  - datasets: ec
  - encoders: gvp
  - partitioners: bioblobs   # or louvain
  - codebooks: none
  - decoders: instance_mil
  - training: baseline
  - tasks: multi-class
```

## Inference / Evaluation

At test time:
- `predicted_class = round(protein_class_pred)` clamped to `[0, C-1]`
- Standard accuracy, macro-F1, etc. computed on these integer predictions
- Blob-level analysis: each blob's committed class is available in `extra`

## Expected behavior

- **Accuracy**: expected to decrease initially compared to embedding-level MIL
- **Blob consistency**: expected to improve — the max constraint forces blob agreement
- **Training speed**: slower convergence due to sparser gradient signal through LSE
- **Entropy penalty**: critical — without it, blobs receive gradient only through
  the LSE winner, starving the partitioner
