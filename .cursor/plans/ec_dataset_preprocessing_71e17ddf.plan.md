---
name: EC Dataset Preprocessing
overview: Refactor proteinshake_dataset.py to integrate download_dataset.py workflow, always use Biopandas for PDB parsing, and keep GVP featurization identical. Focus on EC dataset only.
todos:
  - id: setup-config
    content: Enhance conf/datasets/ec.yaml and create test config
    status: completed
  - id: create-atom-repr
    content: Create utils/atom_representation.py with Biopandas utilities
    status: completed
  - id: integrate-download
    content: Add download_and_prepare_ec_dataset() to proteinshake_dataset.py
    status: completed
    dependencies:
      - create-atom-repr
  - id: add-pdb-loader
    content: Add load_from_pdb_csv_structure() using Biopandas
    status: completed
    dependencies:
      - create-atom-repr
  - id: refactor-get-dataset
    content: Modify get_dataset() for EC to check/create PDB+CSV structure
    status: completed
    dependencies:
      - integrate-download
      - add-pdb-loader
  - id: cleanup-code
    content: Remove JSON caching and old generator_to_structures code
    status: completed
    dependencies:
      - refactor-get-dataset
  - id: create-test-script
    content: Create test_preprocessing.py and validate all components
    status: completed
    dependencies:
      - cleanup-code
---

# EC Dataset Preprocessing Refactoring Plan

## Overview

Refactor `utils/proteinshake_dataset.py` to:

1. **Integrate** `download_dataset.py` workflow into `get_dataset()` 
2. **Always use Biopandas** for PDB parsing (no raw dict fallback)
3. **Keep GVP featurization identical** (same features, same dimensions)
4. **Focus on EC dataset only** (other datasets later)

## Current vs. Proposed Architecture

### Current Flow (proteinshake_dataset.py)

```
ProteinShake API → generator_to_structures() → JSON cache → ProteinClassificationDataset
                    ↓ (manual dict parsing)
                    Extract backbone atoms from raw dict
```

### Proposed Flow

```
Check PDB+CSV exists?
  No  → Run download_dataset() workflow → Create PDB+CSV structure
  Yes → Load from existing PDB+CSV

PDB files → Biopandas parser → Backbone coords → ProteinClassificationDataset (unchanged)
```

---

## Implementation Plan

### 1. Enhance Dataset Config: [conf/datasets/ec.yaml](conf/datasets/ec.yaml)

```yaml
dataset_name: ec
split: structure  # or 'random'
split_similarity_threshold: 0.7
data_dir: /data/oliver_lab/wangx86/bioblobs/proteinshake_data
test_mode: false
edge_types: knn_30

# NEW: Encoder configuration
encoder: gvp  # Future: 'gearnet', 'egnn', etc.

# NEW: Preprocessing parameters
preprocessing:
  use_biopandas: true  # Always use Biopandas for PDB parsing
  min_backbone_completion: 0.5  # Filter proteins with <50% complete backbone
  
# GVP encoder params (backward compatible - keep at top level)
num_rbf: 16
num_positional_embeddings: 16
```

### 2. Create Biopandas Utility Module: [utils/atom_representation.py](utils/atom_representation.py)

**Purpose**: Replace manual backbone atom extraction with Biopandas-based parsing

**Key Functions**:

```python
def parse_pdb_file(pdb_path: str) -> pd.DataFrame:
    """Parse PDB file using Biopandas PandasPdb.
    
    Returns:
        DataFrame with columns: atom_type, x, y, z, residue_number, 
                                residue_type, chain_id, etc.
    """
    from biopandas.pdb import PandasPdb
    ppdb = PandasPdb().read_pdb(pdb_path)
    return ppdb.df['ATOM']  # Returns ATOM records as DataFrame

def extract_backbone_coords(df: pd.DataFrame, sequence: str) -> Tuple[List, List, str]:
    """Extract N, CA, C, O coordinates for all residues in order.
    
    Args:
        df: Biopandas DataFrame from parse_pdb_file()
        sequence: Protein sequence string
    
    Returns:
        coords: List of [[N, CA, C, O], ...] coordinates per residue
        resnums: List of residue numbers
        adjusted_seq: Sequence adjusted to match coord length
        
    Missing backbone atoms get [inf, inf, inf]
    """
    # Group by residue_number
    # For each residue, extract N, CA, C, O coords
    # Handle missing atoms with [inf, inf, inf]
    # Align sequence length with coord length (truncate or pad with 'X')
    pass

def validate_backbone_completion(coords: List, min_completion: float = 0.5) -> Tuple[bool, float]:
    """Check if structure has sufficient complete backbone atoms.
    
    Args:
        coords: List of [[N, CA, C, O], ...] per residue
        min_completion: Minimum fraction of complete residues required
    
    Returns:
        is_valid: True if completion >= min_completion
        completion_rate: Fraction of residues with all 4 backbone atoms
    """
    complete_count = sum(1 for residue in coords 
                        if all(coord != [inf, inf, inf] for coord in residue))
    completion_rate = complete_count / len(coords) if coords else 0.0
    return completion_rate >= min_completion, completion_rate
```

**Replaces**: Lines 379-447 in `proteinshake_dataset.py` `generator_to_structures()`

---

### 3. Integrate download_dataset.py into get_dataset(): [utils/proteinshake_dataset.py](utils/proteinshake_dataset.py)

**Major Changes**:

#### 3.1 Add integrated download function

```python
def download_and_prepare_ec_dataset(data_dir: str, split: str, split_similarity_threshold: float):
    """Integrate download_dataset.py workflow.
    
    Creates PDB+CSV structure if it doesn't exist:
        data_dir/ec_proteinshake/
        ├── pdb/*.pdb
        ├── {split}/train_split.csv, val_split.csv, test_split.csv
        └── labels.csv
    """
    from proteinshake.tasks import EnzymeClassTask
    from utils.visualization import protein_to_pdb
    
    output_dir = Path(data_dir) / "ec_proteinshake"
    pdb_dir = output_dir / "pdb"
    split_dir = output_dir / split
    
    # Load ProteinShake task
    task = EnzymeClassTask(
        split=split, 
        split_similarity_threshold=split_similarity_threshold,
        root=data_dir
    )
    
    # Save PDB files and create split CSVs
    # (Similar to download_dataset.py logic but integrated)
    
    return output_dir, task.token_map, task.num_classes
```

#### 3.2 Add PDB+CSV loader function

```python
def load_from_pdb_csv_structure(
    data_dir: str, 
    dataset_name: str, 
    split: str,
    min_completion: float,
    edge_types: str,
    test_mode: bool = False
) -> Tuple[ProteinClassificationDataset, ProteinClassificationDataset, 
           ProteinClassificationDataset, int]:
    """Load EC dataset from PDB+CSV structure using Biopandas.
    
    Expected structure:
        data_dir/ec_proteinshake/
        ├── pdb/*.pdb
        ├── {split}/train_split.csv, val_split.csv, test_split.csv
        └── labels.csv
    
    Returns:
        (train_dataset, val_dataset, test_dataset, num_classes)
    """
    from utils.atom_representation import (
        parse_pdb_file, 
        extract_backbone_coords,
        validate_backbone_completion
    )
    
    base_path = Path(data_dir) / "ec_proteinshake"
    pdb_dir = base_path / "pdb"
    split_dir = base_path / split
    
    # Load labels
    labels_df = pd.read_csv(base_path / "labels.csv")
    label_map = dict(zip(labels_df['pdb_id'], labels_df['label']))
    num_classes = labels_df['label'].max() + 1
    
    # Load each split
    structures = {}
    for split_name in ['train', 'val', 'test']:
        split_csv = split_dir / f"{split_name}_split.csv"
        pdb_ids = pd.read_csv(split_csv)['pdb_id'].tolist()
        
        if test_mode:
            pdb_ids = pdb_ids[:10]  # Limit for testing
        
        split_structures = []
        for pdb_id in tqdm(pdb_ids, desc=f"Loading {split_name}"):
            pdb_path = pdb_dir / f"{pdb_id}.pdb"
            
            # Parse with Biopandas
            df = parse_pdb_file(str(pdb_path))
            sequence = get_sequence_from_pdb(df)  # Extract from PDB
            
            # Extract backbone coords
            coords, resnums, adjusted_seq = extract_backbone_coords(df, sequence)
            
            # Validate completion
            is_valid, completion_rate = validate_backbone_completion(
                coords, min_completion
            )
            if not is_valid:
                continue
            
            # Create structure dict (same format as current implementation)
            split_structures.append({
                'name': pdb_id,
                'seq': adjusted_seq,
                'coords': coords,
                'label': label_map[pdb_id],
                'resnum': resnums
            })
        
        structures[split_name] = split_structures
    
    # Create datasets using existing ProteinClassificationDataset
    train_dataset = ProteinClassificationDataset(
        structures['train'], num_classes=num_classes, edge_types=edge_types
    )
    val_dataset = ProteinClassificationDataset(
        structures['val'], num_classes=num_classes, edge_types=edge_types
    )
    test_dataset = ProteinClassificationDataset(
        structures['test'], num_classes=num_classes, edge_types=edge_types
    )
    
    return train_dataset, val_dataset, test_dataset, num_classes
```

#### 3.3 Refactor get_dataset() for EC

```python
def get_dataset(
    dataset_name, 
    split="structure", 
    split_similarity_threshold=0.7, 
    data_dir="./data", 
    test_mode=False, 
    edge_types="knn_30"
):
    """Get train, validation, and test datasets.
    
    For EC dataset: Uses PDB+CSV structure with Biopandas parsing.
    For GO dataset: Delegates to go_dataset.py (unchanged).
    """
    
    if dataset_name == "ec":
        # Check if PDB+CSV structure exists
        base_path = Path(data_dir) / "ec_proteinshake"
        pdb_dir = base_path / "pdb"
        split_dir = base_path / split
        labels_file = base_path / "labels.csv"
        
        # If not exists, run integrated download
        if not (pdb_dir.exists() and split_dir.exists() and labels_file.exists()):
            print(f"PDB+CSV structure not found. Creating it now...")
            download_and_prepare_ec_dataset(data_dir, split, split_similarity_threshold)
        
        # Load using Biopandas
        return load_from_pdb_csv_structure(
            data_dir=data_dir,
            dataset_name=dataset_name,
            split=split,
            min_completion=0.5,
            edge_types=edge_types,
            test_mode=test_mode
        )
    
    elif dataset_name == "go":
        # Delegate to existing GO dataset handler
        raise ExceptionType((f"do not implemented yet")
    
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
```

**Code to Remove/Simplify**:

- Lines 506-670: JSON caching logic → Remove (replaced by PDB+CSV)
- Lines 313-483: `generator_to_structures()` → Remove 
- Lines 379-447: Manual backbone parsing → Replace with `atom_representation.py` calls

---

### 4. Keep ProteinClassificationDataset Unchanged

**Critical**: Lines 71-311 in [utils/proteinshake_dataset.py](utils/proteinshake_dataset.py)

The `ProteinClassificationDataset` class and its `_featurize_as_graph()` method **remain completely unchanged**:

- Same input format: `{'name', 'seq', 'coords', 'label', 'resnum'}`
- Same CA node extraction: `X_ca = coords[:, 1]`
- Same GVP features:
                                                                                                                                                                                                                                                                - `node_s`: Dihedrals (6D: cos/sin of phi, psi, omega)
                                                                                                                                                                                                                                                                - `node_v`: Orientations + sidechains (3x3)
                                                                                                                                                                                                                                                                - `edge_s`: RBF + positional embeddings (32D)
                                                                                                                                                                                                                                                                - `edge_v`: Normalized direction vectors (1x3)
- Same edge construction: KNN or radius graph
- Same output: `torch_geometric.data.Data` object

**Why unchanged?**: Only the data loading changes (PDB+CSV → Biopandas). The structure format fed to the dataset remains identical.

---

### 5. Create Test Script: [test_preprocessing.py](test_preprocessing.py)

```python
import hydra
from omegaconf import DictConfig
from utils.proteinshake_dataset import get_dataset, create_dataloader
from pathlib import Path

@hydra.main(config_path="conf/datasets", config_name="ec", version_base="1.1")
def test_ec_preprocessing(cfg: DictConfig):
    """Test EC dataset preprocessing with Biopandas."""
    
    print("=" * 70)
    print("EC DATASET PREPROCESSING TEST")
    print("=" * 70)
    
    # Test 1: Check or create PDB+CSV structure
    print("\n[1/6] Checking PDB+CSV structure...")
    base_path = Path(cfg.data_dir) / "ec_proteinshake"
    if not base_path.exists():
        print("  → Will be created automatically by get_dataset()")
    else:
        print(f"  ✓ Found at {base_path}")
    
    # Test 2: Load dataset (with test_mode limiting samples)
    print("\n[2/6] Loading EC dataset (test mode: 10 samples per split)...")
    train_ds, val_ds, test_ds, num_classes = get_dataset(
        dataset_name=cfg.dataset_name,
        split=cfg.split,
        split_similarity_threshold=cfg.split_similarity_threshold,
        data_dir=cfg.data_dir,
        test_mode=True,  # Limit to 10 samples
        edge_types=cfg.edge_types
    )
    print(f"  ✓ Loaded: {len(train_ds)} train, {len(val_ds)} val, {len(test_ds)} test")
    print(f"  ✓ Number of classes: {num_classes}")
    
    # Test 3: Check first sample structure
    print("\n[3/6] Verifying sample structure...")
    sample = train_ds[0]
    print(f"  ✓ Sample keys: {sample.keys}")
    print(f"  ✓ Sequence length: {len(sample.seq)}")
    print(f"  ✓ Coords shape: {sample.x.shape}")
    print(f"  ✓ Label: {sample.y.item()}")
    
    # Test 4: Verify GVP feature dimensions
    print("\n[4/6] Checking GVP feature dimensions...")
    print(f"  node_s (dihedrals): {sample.node_s.shape}")  # Expected: [N, 6]
    print(f"  node_v (orientations+sidechains): {sample.node_v.shape}")  # Expected: [N, 3, 3]
    print(f"  edge_s (rbf+pos_embed): {sample.edge_s.shape}")  # Expected: [E, 32]
    print(f"  edge_v (directions): {sample.edge_v.shape}")  # Expected: [E, 1, 3]
    assert sample.node_s.shape[1] == 6, "node_s should be 6D"
    assert sample.node_v.shape[1:] == (3, 3), "node_v should be [N, 3, 3]"
    print("  ✓ All dimensions match GVP spec")
    
    # Test 5: Verify CA-only nodes
    print("\n[5/6] Verifying CA-only graph nodes...")
    num_nodes = sample.x.shape[0]
    num_residues = len(sample.seq)
    assert num_nodes == num_residues, f"Nodes ({num_nodes}) should match residues ({num_residues})"
    print(f"  ✓ Using CA atoms only: {num_nodes} nodes")
    
    # Test 6: Create DataLoader and fetch batch
    print("\n[6/6] Testing DataLoader...")
    loader = create_dataloader(train_ds, batch_size=2, num_workers=0, shuffle=False)
    batch = next(iter(loader))
    print(f"  ✓ Batch created: {batch.num_graphs} graphs")
    print(f"  ✓ Total nodes in batch: {batch.x.shape[0]}")
    print(f"  ✓ Total edges in batch: {batch.edge_index.shape[1]}")
    
    print("\n" + "=" * 70)
    print("✅ EC DATASET PREPROCESSING VALIDATION COMPLETE")
    print("=" * 70)

if __name__ == "__main__":
    test_ec_preprocessing()
```

**Config**: [conf/test_preprocessing.yaml](conf/test_preprocessing.yaml)

```yaml
defaults:
 - datasets: ec

# Override for testing
data_dir: /data/oliver_lab/wangx86/bioblobs/proteinshake_data
test_mode: true
```

---

## File Changes Summary

| File | Action | Details |

|------|--------|---------|

| [conf/datasets/ec.yaml](conf/datasets/ec.yaml) | Enhance | Add `encoder`, `preprocessing` sections |

| [conf/test_preprocessing.yaml](conf/test_preprocessing.yaml) | Create | Test configuration |

| [utils/atom_representation.py](utils/atom_representation.py) | Create | Biopandas PDB parsing utilities (3 functions) |

| [utils/proteinshake_dataset.py](utils/proteinshake_dataset.py) | Major refactor | Add: `download_and_prepare_ec_dataset()`, `load_from_pdb_csv_structure()`, modify `get_dataset()` for EC. Keep: `ProteinClassificationDataset` unchanged |

| [test_preprocessing.py](test_preprocessing.py) | Create | Hydra-based test script |

**Out of Scope**:

- `go_dataset.py` - No changes
- `download_dataset.py` - No changes (logic integrated into proteinshake_dataset.py)
- `visualization.py` - No changes
- Other datasets (GO, SCOP, protein family)

---

## Key Design Decisions

1. **Integrated download workflow**: No need to run `download_dataset.py` separately - it's integrated into `get_dataset()`
2. **Always Biopandas**: `use_biopandas: true` always - no fallback to raw dict parsing
3. **PDB+CSV as canonical format**: Single source of truth for dataset storage
4. **Identical GVP featurization**: Zero changes to `ProteinClassificationDataset` class
5. **CA atoms only**: Continue using carbon alpha as graph nodes
6. **No Graphein**: Biopandas sufficient for PDB parsing
7. **EC dataset focus**: Other datasets will be migrated later using same pattern
8. **Backward compatible**: Keep `edge_types`, `num_rbf` at config top level so existing code works

---

## Data Flow Diagram

```mermaid
flowchart TD
    Start[get_dataset called]
    
    CheckPDB{PDB+CSV exists?}
    
    Download[download_and_prepare_ec_dataset]
    PSTask[ProteinShake EnzymeClassTask]
    SavePDB[Save PDB files + CSVs + labels]
    
    LoadCSV[Load split CSVs + labels.csv]
    
    ForEach[For each PDB ID in split]
    Biopandas[parse_pdb_file]
    ExtractBB[extract_backbone_coords]
    Validate[validate_backbone_completion]
    
    Structure[Create structure dict]
    Dataset[ProteinClassificationDataset]
    Featurize[_featurize_as_graph]
    
    GVPFeatures[GVP Features:<br/>dihedrals, orientations,<br/>sidechains, RBF, pos_embed]
    
    Output[train/val/test datasets]
    
    Start --> CheckPDB
    CheckPDB -->|No| Download
    Download --> PSTask
    PSTask --> SavePDB
    SavePDB --> LoadCSV
    
    CheckPDB -->|Yes| LoadCSV
    LoadCSV --> ForEach
    ForEach --> Biopandas
    Biopandas --> ExtractBB
    ExtractBB --> Validate
    Validate -->|Pass| Structure
    Structure --> Dataset
    Dataset --> Featurize
    Featurize --> GVPFeatures
    GVPFeatures --> Output
    
    Validate -->|Fail| ForEach
```

---

## Implementation Checklist

### Phase 1: Setup & Utilities

- [ ] Enhance `conf/datasets/ec.yaml` with encoder and preprocessing params
- [ ] Create `conf/test_preprocessing.yaml` for testing
- [ ] Create `utils/atom_representation.py` with 3 functions:
                                                                - [ ] `parse_pdb_file()`
                                                                - [ ] `extract_backbone_coords()`
                                                                - [ ] `validate_backbone_completion()`

### Phase 2: Integrate Download Workflow

- [ ] Add `download_and_prepare_ec_dataset()` to `proteinshake_dataset.py`
                                                                - [ ] Load ProteinShake EnzymeClassTask
                                                                - [ ] Save PDB files using `protein_to_pdb()`
                                                                - [ ] Create split CSVs (train/val/test_split.csv)
                                                                - [ ] Create labels.csv

### Phase 3: Add PDB+CSV Loader

- [ ] Add `load_from_pdb_csv_structure()` to `proteinshake_dataset.py`
                                                                - [ ] Load labels.csv and split CSVs
                                                                - [ ] For each PDB, use Biopandas to parse
                                                                - [ ] Extract backbone coords using `atom_representation.py`
                                                                - [ ] Validate completion rate
                                                                - [ ] Create structure dicts in same format as before
                                                                - [ ] Return ProteinClassificationDataset instances

### Phase 4: Refactor get_dataset()

- [ ] Modify `get_dataset()` for EC dataset:
                                                                - [ ] Check if PDB+CSV structure exists
                                                                - [ ] If not, call `download_and_prepare_ec_dataset()`
                                                                - [ ] Call `load_from_pdb_csv_structure()`
                                                                - [ ] Keep GO dataset delegation unchanged

### Phase 5: Cleanup

- [ ] Remove old JSON caching logic (lines 569-670)
- [ ] Remove or simplify `generator_to_structures()` (lines 313-483)
- [ ] Verify `ProteinClassificationDataset` remains unchanged (lines 71-311)

### Phase 6: Testing

- [ ] Create `test_preprocessing.py` script
- [ ] Run test with `test_mode=True` (10 samples per split)
- [ ] Verify:
                                                                - [ ] PDB+CSV structure created correctly
                                                                - [ ] Biopandas parsing works
                                                                - [ ] Feature dimensions match GVP spec
                                                                - [ ] CA-only nodes confirmed
                                                                - [ ] DataLoader batching works

---

## Expected Outcomes

### Before (Current)

- Dataset loading: ~5-10 minutes first time
- Data format: JSON cache files (3 large files)
- Parsing: Manual dict iteration
- Extensibility: Hard to add new encoders

### After (Proposed)

- Dataset loading: ~5-10 minutes first time (auto-downloads if needed), <1 minute subsequent loads
- Data format: PDB files + CSV splits (human-readable, reusable)
- Parsing: Biopandas (standardized, robust)
- Extensibility: Easy to add new encoders via config

### Compatibility

- ✅ Existing training scripts work without changes
- ✅ Same feature dimensions and graph structure
- ✅ Same model inputs
- ✅ GO dataset unaffected

---

## Testing Plan

### Unit Tests

```bash
# Test atom_representation.py functions
pytest utils/test_atom_representation.py

# Test individual components
python -c "from utils.atom_representation import parse_pdb_file; ..."
```

### Integration Test

```bash
# Run full preprocessing test
python test_preprocessing.py

# Expected output:
# [1/6] Checking PDB+CSV structure... ✓
# [2/6] Loading EC dataset... ✓ Loaded: 10 train, 10 val, 10 test
# [3/6] Verifying sample structure... ✓
# [4/6] Checking GVP feature dimensions... ✓
# [5/6] Verifying CA-only graph nodes... ✓
# [6/6] Testing DataLoader... ✓
# ✅ EC DATASET PREPROCESSING VALIDATION COMPLETE
```

### Full Training Test

```bash
# Run with actual training script (test mode)
python run_bioblobs_multistage.py data.test_mode=true

# Should work identically to current version
```

---

## Migration Notes

### For Users

1. **No action required** - First run will auto-download and create PDB+CSV structure
2. Old JSON cache files can be safely deleted after migration
3. PDB+CSV structure is in `{data_dir}/ec_proteinshake/`

### For Developers

1. New encoder implementations should:

                                                                                                - Add encoder name to `conf/datasets/ec.yaml`
                                                                                                - Create encoder-specific featurization in `ProteinClassificationDataset`
                                                                                                - Keep same structure dict format: `{'name', 'seq', 'coords', 'label', 'resnum'}`

2. To extend to other datasets (GO, SCOP):

                                                                                                - Follow same pattern: `download_and_prepare_*_dataset()`
                                                                                                - Use same `atom_representation.py` utilities
                                                                                                - Keep dataset-specific logic separate

---

## Potential Issues & Solutions

| Issue | Solution |

|-------|----------|

| Biopandas not installed | Add to requirements.txt: `biopandas>=0.4.0` |

| PDB parsing fails for some proteins | Already handled with [inf, inf, inf] for missing atoms |

| Disk space for PDB files | ~500MB for EC dataset (acceptable) |

| First-time download slow | Expected, only happens once. Progress bars help |

| Sequence-coord mismatch | Already handled: truncate or pad sequence to match coords |

| Low backbone completion | Filtered at 50% threshold (configurable) |

---

## Future Enhancements

1. **Add more encoders**: GearNet, EGNN, ProteinMPNN features
2. **Extend to other datasets**: GO, SCOP, ProteinFamily using same pattern
3. **Cache Biopandas parsing**: Save parsed DataFrames for even faster loading
4. **Parallel PDB loading**: Use multiprocessing for faster initial load
5. **Residue-level features**: Extend beyond backbone atoms if needed

---

## References

- **Current implementation**: [utils/proteinshake_dataset.py](utils/proteinshake_dataset.py) lines 71-714
- **Download workflow**: [utils/download_dataset.py](utils/download_dataset.py)
- **Biopandas docs**: https://biopandas.github.io/biopandas/
- **ProteinShake**: https://github.com/BorgwardtLab/proteinshake