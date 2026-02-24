# Dataset Preprocessing Workflow

This document describes the dataset preprocessing workflow in `utils/proteinshake_dataset.py` when running `run_bioblobs_multistage.py`, assuming the dataset hasn't been downloaded yet.

## Overview

The preprocessing pipeline converts raw protein structures from ProteinShake datasets into featurized graph representations suitable for training neural networks. The workflow consists of two main phases: **dataset acquisition & splitting** and **graph featurization**.

---

## 1. Dataset Acquisition & Splitting

### 1.1 Task Loading
The `get_dataset()` function (line 485-711) initiates the workflow by loading the appropriate ProteinShake task:

- **EC (Enzyme Classification)**: `EnzymeClassTask`
- **Protein Family**: `ProteinFamilyTask`  
- **SCOP-FA (Structural Classification)**: `StructuralClassTask`
- **GO (Gene Ontology)**: Custom multi-label handler

**Key Parameters:**
- `split`: Split method ('random', 'sequence', 'structure')
- `split_similarity_threshold`: Similarity threshold for splitting (default: 0.7)
- `data_dir`: Storage directory for downloaded data and processed files

### 1.2 First Download (if needed)
When the dataset doesn't exist:
- ProteinShake automatically downloads raw protein structures from remote sources
- Data is stored in `{data_dir}/{dataset_name}/` directory
- The task provides train/val/test indices and a label-to-integer mapping (`token_map`)

### 1.3 Data Splitting
The dataset is split BEFORE conversion to structures:
- Loads all proteins into memory as a list (line 607)
- Creates split generators using pre-defined indices (lines 611-614)
- This prevents index mismatches caused by filtering during conversion

---

## 2. Structure Conversion

### 2.1 Generator to Structures (`generator_to_structures`, lines 313-483)

This function performs a **two-pass conversion**:

#### **First Pass: Label Collection**
- Iterates through all proteins to collect unique labels
- Creates `token_map`: maps string labels → integer indices
- Stores temporary data for second pass processing

#### **Second Pass: Structure Processing**

For each protein:

**a) Extract Metadata**
- Protein ID, sequence, and label
- Atom coordinates (x, y, z) and types
- Residue numbers

**b) Group Backbone Atoms** (lines 384-388)
- Collects backbone atoms per residue: N, CA, C, O
- Builds coordinate arrays in residue order
- Handles missing atoms by assigning `[inf, inf, inf]` coordinates

**c) Quality Filtering** (lines 407-411)
- Calculates completion rate: `complete_residues / total_residues`
- **Filters out proteins with completion < 50%**
- Logs proteins with partial residues for debugging

**d) Sequence-Coordinate Alignment** (lines 432-447)
- Truncates sequence if longer than coordinates
- Pads sequence with 'X' (unknown amino acid) if shorter
- Ensures sequence length matches coordinate length

**e) Save Structures**
Each validated protein becomes a dictionary:
```python
{
    "name": protein_id,
    "seq": adjusted_sequence,
    "coords": [[N, CA, C, O], ...],  # Per-residue backbone coordinates
    "label": integer_label,
    "resnum": [residue_numbers]
}
```

### 2.2 Caching Mechanism (lines 569-670)

**Saves processed data as JSON files:**
```
data/{dataset}/{split}/
├── {dataset}_train.json
├── {dataset}_val.json
├── {dataset}_test.json
├── {dataset}_token_map.json
└── {dataset}_*_filtered_indices.json
```

**On subsequent runs:**
- Checks if JSON files exist
- Loads pre-processed structures directly from disk
- Skips expensive re-conversion

---

## 3. Graph Featurization

### 3.1 ProteinClassificationDataset (`__getitem__`, lines 169-254)

For each protein structure, the dataset converts it to a `torch_geometric.data.Data` graph:

#### **Node Features**

**Sequence Encoding** (lines 178-182)
- Maps amino acids to integers using `letter_to_num` dictionary
- 20 standard amino acids + 'X' (unknown) = 21 tokens
- Handles out-of-bounds values by clamping to [0, 20]

**Geometric Features**
- **Dihedrals** (`node_s`): Backbone dihedral angles (φ, ψ, ω) as [cos, sin] pairs
- **Orientations** (`node_v`): Forward/backward vectors between CA atoms
- **Sidechains** (`node_v`): Normalized sidechain direction vectors

#### **Edge Construction** (lines 213-218)

Based on `edge_types` parameter (e.g., "knn_30", "eps_16"):

- **K-Nearest Neighbors (KNN)**: Connects each CA atom to its K nearest neighbors
- **Radius Graph (EPS)**: Connects CA atoms within radius r Angstroms

**Edge Features**
- **RBF Encoding** (`edge_s`): Radial Basis Function encoding of pairwise distances
- **Positional Embeddings** (`edge_s`): Sequence position differences between connected residues
- **Directional Vectors** (`edge_v`): Normalized 3D vectors between CA atoms

#### **Final Graph Structure**

```python
Data(
    x=CA_coordinates,           # [N, 3] CA atom positions
    seq=sequence_indices,       # [N] amino acid type indices
    node_s=scalar_features,     # [N, 6] dihedral angles
    node_v=vector_features,     # [N, 3, 3] orientations + sidechains
    edge_s=edge_scalars,        # [E, num_rbf + num_pos_embed]
    edge_v=edge_vectors,        # [E, 1, 3] directional vectors
    edge_index=connectivity,    # [2, E] edge list
    mask=valid_residues,        # [N] bool mask for finite coordinates
    y=class_label,              # Scalar integer label
    name=protein_id,
    resnum=residue_numbers
)
```

### 3.2 DataLoader Creation (line 435-442 in run_bioblobs_multistage.py)

- Wraps datasets in PyTorch Geometric `DataLoader`
- Batches graphs with automatic collation
- Creates separate loaders for train/val/test splits

---

## 4. Usage in Multi-Stage Training

In `run_bioblobs_multistage.py`:

```python
# 1. Load preprocessed datasets (lines 425-432)
train_dataset, val_dataset, test_dataset, num_classes = get_dataset(
    dataset_name="ec",
    split="structure", 
    split_similarity_threshold=0.7,
    data_dir="./data",
    test_mode=False,
    edge_types="knn_30"
)

# 2. Create dataloaders (lines 435-442)
train_loader = create_dataloader(train_dataset, batch_size=32, num_workers=4)
val_loader = create_dataloader(val_dataset, batch_size=32, num_workers=4)
test_loader = create_dataloader(test_dataset, batch_size=32, num_workers=4)

# 3. Use in training (line 482-485)
trainer.fit(model, train_loader, val_loader)
```

---

## Key Design Decisions

1. **Pre-Split Conversion**: Splitting happens BEFORE structure conversion to avoid index misalignment from filtering

2. **Quality Filtering**: Proteins with <50% complete backbone atoms are discarded to ensure data quality

3. **Sequence-Coordinate Alignment**: Automatic truncation/padding ensures no length mismatches

4. **Caching**: Processed structures saved as JSON to avoid expensive reprocessing

5. **Flexible Edge Construction**: Supports both KNN and radius-based graph construction

6. **Robust Handling**: Gracefully handles missing atoms, unknown amino acids, and coordinate issues

---

## Statistics Reported

During preprocessing, the pipeline reports:

- Total proteins processed
- Successfully converted proteins
- Proteins with partial residues (50-100% complete)
- Success rate
- List of proteins with low completion rates (<10%)
- Final dataset sizes for train/val/test splits

This information helps diagnose data quality issues and understand filtering impact.
