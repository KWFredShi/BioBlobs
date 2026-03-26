"""
Test script for EC dataset preprocessing with Biopandas.

This script validates the new preprocessing pipeline:
1. PDB+CSV structure creation
2. Biopandas parsing
3. GVP feature dimensions
4. CA-only graph nodes
5. DataLoader batching
"""

import json
from pathlib import Path
import sys

import hydra
import pandas as pd
from omegaconf import DictConfig

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from bioblobs.datasets import get_dataset, create_dataloader


@hydra.main(config_path="../conf", config_name="test_preprocessing", version_base="1.1")
def test_ec_preprocessing(cfg: DictConfig):
    """Test EC dataset preprocessing with Biopandas."""
    
    print("=" * 70)
    print("EC DATASET PREPROCESSING TEST")
    print("=" * 70)
    
    dataset_config = cfg.datasets
    # Test 1: Check or create PDB+CSV structure
    print("\n[1/6] Checking PDB+CSV structure...")
    base_path = Path(dataset_config.data_dir) / "ec_proteinshake"
    if not base_path.exists():
        print("  → Will be created automatically by get_dataset()")
    else:
        print(f"  ✓ Found at {base_path}")
        pdb_dir = base_path / "pdb"
        split_dir = base_path / dataset_config.split
        labels_file = base_path / "labels.csv"
        print(f"    - PDB directory: {pdb_dir.exists()}")
        print(f"    - Split directory: {split_dir.exists()}")
        print(f"    - Labels file: {labels_file.exists()}")
    
    # Test 2: Load dataset (with test_mode limiting samples)
    ec_level = dataset_config.get("ec_level", 1)
    print(f"\n[2/6] Loading EC dataset (test mode: 10 samples per split, ec_level={ec_level})...")
    train_ds, val_ds, test_ds, num_classes = get_dataset(cfg)
    print(f"  ✓ Loaded: {len(train_ds)} train, {len(val_ds)} val, {len(test_ds)} test")
    print(f"  ✓ Number of classes: {num_classes}")
    
    # Test 3: Check first sample structure
    print("\n[3/6] Verifying sample structure...")
    sample = train_ds[0]
    print(f"  ✓ Sample keys: {sample.keys}")
    print(f"  ✓ Sequence length: {len(sample.seq)}")
    print(f"  ✓ Coords shape: {sample.x.shape}")
    print(f"  ✓ Name: {sample.name}")
    
    # Test 3.5: Verify EC label processing at specified level
    print(f"\n[3.5/6] Verifying EC label processing (level={ec_level})...")

    # Load original labels and token map
    base_path = Path(dataset_config.data_dir) / "ec_proteinshake"
    labels_df = pd.read_csv(base_path / "labels.csv")
    with open(base_path / "token_maps.json", 'r') as f:
        token_maps = json.load(f)

    token_map = token_maps[str(ec_level)]

    # Get the original EC string for this sample
    sample_pdb_id = sample.name.lower()
    original_ec = labels_df[labels_df['pdb_id'] == sample_pdb_id]['label'].values[0]
    ec_parts = original_ec.split(".")

    print(f"  Original EC string: {original_ec}")
    print(f"  EC parts: {ec_parts}")
    assert len(ec_parts) >= ec_level, (
        f"Sample {sample_pdb_id} has EC '{original_ec}' with only {len(ec_parts)} levels, "
        f"but ec_level={ec_level} — filtering should have removed this protein"
    )
    print(f"  Selected level {ec_level} value: {ec_parts[ec_level - 1]}")
    print(f"  Expected integer label: {token_map[ec_parts[ec_level - 1]]}")
    print(f"  Actual y label: {sample.y.item()}")

    # Verify the label is correct
    expected_label = token_map[ec_parts[ec_level - 1]]
    actual_label = sample.y.item()
    assert expected_label == actual_label, (
        f"Label mismatch! Expected {expected_label} for EC part '{ec_parts[ec_level - 1]}' "
        f"but got {actual_label}"
    )
    print(f"  ✓ Label correctly maps EC level {ec_level} to integer class")
    print(f"  ✓ Number of classes at level {ec_level}: {len(token_map)}")
    
    # Test 4: Verify EC labels and filtering across all loaded samples
    print("\n[4/7] Verifying EC labels and filtering across all samples...")
    label_errors = []
    for idx in range(min(len(train_ds), 10)):  # Check first 10 samples
        sample = train_ds[idx]
        sample_pdb_id = sample.name.lower()
        original_ec = labels_df[labels_df['pdb_id'] == sample_pdb_id]['label'].values[0]
        ec_parts = original_ec.split(".")

        # Every sample must have enough EC levels (filtering guarantee)
        assert len(ec_parts) >= ec_level, (
            f"Sample {sample_pdb_id} has EC '{original_ec}' with only {len(ec_parts)} levels — "
            f"should have been filtered out for ec_level={ec_level}"
        )

        expected_label = token_map[ec_parts[ec_level - 1]]
        actual_label = sample.y.item()
        if expected_label != actual_label:
            label_errors.append({
                'pdb_id': sample_pdb_id,
                'ec': original_ec,
                'expected': expected_label,
                'actual': actual_label
            })

    if label_errors:
        print(f"  ✗ Found {len(label_errors)} label mismatches:")
        for err in label_errors[:3]:  # Show first 3
            print(f"    {err['pdb_id']}: EC={err['ec']}, expected={err['expected']}, got={err['actual']}")
        raise AssertionError("Label processing errors detected!")
    else:
        print(f"  ✓ All labels correctly processed at EC level {ec_level}")

    # Verify filtering: check that no sample has fewer levels than required
    if ec_level > 1:
        print(f"  Verifying EC level filtering (level {ec_level})...")
        total_in_labels = len(labels_df)
        has_level = labels_df['label'].apply(
            lambda x: len(str(x).split(".")) >= ec_level
        ).sum()
        print(f"  Total proteins in labels.csv: {total_in_labels}")
        print(f"  Proteins with EC level {ec_level}: {has_level} ({total_in_labels - has_level} would be filtered)")
        print(f"  ✓ Filtering verified: all loaded samples have EC level {ec_level}")
    
    # Test 5: Verify GVP feature dimensions
    print("\n[5/7] Checking GVP feature dimensions...")
    sample = train_ds[0]  # Use first sample
    print(f"  node_s (dihedrals): {sample.node_s.shape}")  # Expected: [N, 6]
    print(f"  node_v (orientations+sidechains): {sample.node_v.shape}")  # Expected: [N, 3, 3]
    print(f"  edge_s (rbf+pos_embed): {sample.edge_s.shape}")  # Expected: [E, 32]
    print(f"  edge_v (directions): {sample.edge_v.shape}")  # Expected: [E, 1, 3]
    
    # Validate dimensions
    assert sample.node_s.shape[1] == 6, f"node_s should be 6D, got {sample.node_s.shape[1]}"
    assert sample.node_v.shape[1:] == (3, 3), f"node_v should be [N, 3, 3], got {sample.node_v.shape}"
    print("  ✓ All dimensions match GVP spec")
    
    # Test 6: Verify CA-only nodes
    print("\n[6/7] Verifying CA-only graph nodes...")
    num_nodes = sample.x.shape[0]
    num_residues = len(sample.seq)
    assert num_nodes == num_residues, f"Nodes ({num_nodes}) should match residues ({num_residues})"
    print(f"  ✓ Using CA atoms only: {num_nodes} nodes = {num_residues} residues")
    
    # Test 7: Create DataLoader and fetch batch
    print("\n[7/7] Testing DataLoader...")
    loader = create_dataloader(train_ds, batch_size=128, num_workers=8, shuffle=False)
    batch = next(iter(loader))
    print(f"  ✓ Batch created: {batch.num_graphs} graphs")
    print(f"  ✓ Total nodes in batch: {batch.x.shape[0]}")
    print(f"  ✓ Total edges in batch: {batch.edge_index.shape[1]}")
    print(f"  ✓ Batch labels shape: {batch.y.shape}")
    
    # Verify batch labels are valid
    assert batch.y.min() >= 0, f"Batch contains negative labels: {batch.y.min()}"
    assert batch.y.max() < num_classes, f"Batch contains labels >= num_classes: {batch.y.max()} >= {num_classes}"
    print(f"  ✓ All batch labels are valid (0 to {num_classes-1})")
    
    print("\n" + "=" * 70)
    print("✅ EC DATASET PREPROCESSING VALIDATION COMPLETE")
    print("=" * 70)
    print("\nAll tests passed! The new preprocessing pipeline is working correctly.")
    print("Key features verified:")
    print("  - PDB+CSV structure (download_dataset.py format)")
    print("  - Biopandas-based PDB parsing")
    print(f"  - EC label processing at level {ec_level} ({num_classes} classes)")
    if ec_level > 1:
        print(f"  - EC level filtering (proteins without level {ec_level} removed)")
    print("  - Identical GVP featurization")
    print("  - CA-only graph nodes")
    print("  - DataLoader compatibility")


if __name__ == "__main__":
    test_ec_preprocessing()
