# GVP Folder Cleanup Plan

## Executive Summary

The `gvp/` folder contains several files from the original GVP paper implementation, but **BioBlobsModel only uses a small subset** of the code. This plan identifies what's actually used vs. what can be safely removed to keep the repository cleaner.

## Current Structure

```
gvp/
├── __init__.py          (15 KB, 378 lines) - Core GVP classes and utilities
├── gvp_encoder.py       (8.4 KB, 208 lines) - NEW: Our modular encoder
├── models.py            (9.5 KB, 241 lines) - CPDModel and MQAModel
├── atom3d.py            (23 KB, 637 lines) - ATOM3D dataset transformations
├── data.py              (9.9 KB, 253 lines) - Dataset utilities
└── __pycache__/
```

## Usage Analysis

### ✅ ACTIVELY USED by BioBlobsModel

**From `gvp/__init__.py`:**
- **Classes (directly imported):**
  - `GVP` - Geometric Vector Perceptron base layer
  - `GVPConvLayer` - Full convolution layer with residual connections
  - `LayerNorm` - LayerNorm for (scalar, vector) tuples

- **Classes (used internally by above):**
  - `GVPConv` - Message passing layer (used by GVPConvLayer)
  - `Dropout` - Dropout for (scalar, vector) tuples (used by GVPConvLayer)
  - `_VDropout` - Vector channel dropout (used by Dropout)

- **Helper functions (used internally):**
  - `tuple_sum()` - Used by GVPConvLayer
  - `tuple_cat()` - Used by GVPConv
  - `tuple_index()` - Used by models.py and GVPConvLayer
  - `_norm_no_nan()` - Used by GVP and LayerNorm
  - `_split()` - Used by GVPConv
  - `_merge()` - Used by GVPConv

**From `gvp/gvp_encoder.py`:**
- `GVP_encoder` - Our new modular encoder (Phase 1 implementation)

### ❌ NOT USED by BioBlobsModel

**From `gvp/models.py`:**
- `CPDModel` - Protein design model (from original GVP paper)
- `MQAModel` - Model quality assessment model (from original GVP paper)
- These import from `__init__.py` but are never instantiated in the project

**From `gvp/atom3d.py`:**
- `BaseTransform` - ATOM3D data transformation
- `BaseModel` - Base model for ATOM3D tasks
- `SMPTransform` - Small molecule properties
- `PPIDataset` - Protein-protein interactions
- `LBATransform` - Ligand binding affinity
- `LEPTransform` - Ligand efficacy prediction
- `MSPTransform` - Mutation stability prediction
- `PSRTransform` - Protein structure ranking
- `RSRTransform` - RNA structure ranking
- `RESDataset` - Residue identity prediction
- **None of these are used** - BioBlobs uses proteinshake_dataset.py instead

**From `gvp/data.py`:**
- `_normalize()` - Used by atom3d.py only
- `_rbf()` - Used by atom3d.py only
- `ProteinGraphDataset` - Not used (we use proteinshake_dataset.py)
- Various other dataset utilities

**From `gvp/__init__.py`:**
- `randn()` - Random tuple generator (possibly unused helper)

## Cleanup Options

### Option 1: Minimal Cleanup (RECOMMENDED)

**Remove large unused files, keep core:**

```bash
# Remove unused files
rm gvp/models.py       # 9.5 KB - CPDModel, MQAModel (unused)
rm gvp/atom3d.py       # 23 KB - ATOM3D datasets (unused)
rm gvp/data.py         # 9.9 KB - Dataset utilities (unused)
```

**Impact:**
- Reduces gvp/ folder size by ~43 KB (74% reduction)
- Keeps all core GVP functionality intact
- Zero risk - only removes completely unused files
- Easy to revert if needed (files in git history)

**Keep:**
- `gvp/__init__.py` - Core GVP classes and utilities (all used)
- `gvp/gvp_encoder.py` - Our new encoder module

### Option 2: Archive Unused Files

**Move to archive instead of deleting:**

```bash
mkdir -p gvp/archived
mv gvp/models.py gvp/archived/
mv gvp/atom3d.py gvp/archived/
mv gvp/data.py gvp/archived/
```

**Impact:**
- Same benefits as Option 1
- Easier to recover if needed (no git checkout required)
- Makes it clear these are reference implementations

### Option 3: Aggressive Cleanup

**Remove unused helpers from `__init__.py`:**

After removing the 3 files, also remove:
- `randn()` function if confirmed unused (need to verify)

**Risk:**
- Higher risk if we missed any indirect usage
- More complex to maintain
- Not recommended unless thorough testing confirms safety

## Verification Checklist

Before cleanup:
- [ ] Run all tests to ensure current functionality works
- [ ] Check if `randn()` is used anywhere: `grep -r "randn" --include="*.py"`
- [ ] Verify no imports from models.py: `grep -r "from gvp.models import\|from gvp import.*Model" --include="*.py"`
- [ ] Verify no imports from atom3d.py: `grep -r "from gvp.atom3d\|from gvp import.*Transform" --include="*.py"`
- [ ] Verify no imports from data.py: `grep -r "from gvp.data import\|ProteinGraphDataset" --include="*.py"`

After cleanup:
- [ ] Run `python development/test_gvp_encoder.py` - should pass
- [ ] Run training script to verify BioBlobsModel still works
- [ ] Check for any import errors

## Recommendation

**Go with Option 1 (Minimal Cleanup):**

1. **Safe**: Only removes files with zero usage
2. **Significant**: Reduces codebase by 43 KB / 1,131 lines
3. **Clean**: Makes it clear what code is actually used
4. **Reversible**: Files remain in git history

The three removed files (`models.py`, `atom3d.py`, `data.py`) are from the original GVP paper implementation but are not used by BioBlobs. They were likely included when initially setting up the project but were never integrated into the BioBlobs architecture.

## Implementation Steps

1. **Backup** (optional): Create a branch before cleanup
   ```bash
   git checkout -b pre-gvp-cleanup
   git checkout main
   ```

2. **Remove files**:
   ```bash
   cd /home/wangx86/ongoing/BioBlobs
   rm gvp/models.py gvp/atom3d.py gvp/data.py
   ```

3. **Test**:
   ```bash
   python development/test_gvp_encoder.py
   # Run main training to verify BioBlobsModel works
   ```

4. **Commit**:
   ```bash
   git add gvp/
   git commit -m "Clean up unused GVP files (models, atom3d, data)"
   ```

## Additional Notes

- The original GVP paper focused on protein design and ATOM3D benchmarks
- BioBlobs adapted only the core GVP architecture for protein classification
- Keeping `__init__.py` intact preserves all the low-level GVP machinery
- Our new `gvp_encoder.py` provides a cleaner interface for future use
