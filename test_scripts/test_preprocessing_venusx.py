"""
Manual smoke test for the VenusX site-fragment dataset path.

Examples:
    python test_scripts/test_preprocessing_venusx.py
    python test_scripts/test_preprocessing_venusx.py datasets.target=Act datasets.split_strategy=MF50
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import hydra
import torch
from omegaconf import DictConfig

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from bioblobs.datasets import create_dataloader, get_dataset
from bioblobs.datasets.venusx_dataset import get_prepared_dataset_root


@hydra.main(config_path="../conf", config_name="test_preprocessing_venusx", version_base="1.1")
def test_venusx_preprocessing(cfg: DictConfig):
    print("=" * 70)
    print("VENUSX DATASET PREPROCESSING TEST")
    print("=" * 70)

    prepared_root = get_prepared_dataset_root(cfg.datasets)
    print(f"\nTarget: {cfg.datasets.target}")
    print(f"Split strategy: {cfg.datasets.split_strategy}")
    print(f"Prepared root: {prepared_root}")
    print(f"Test mode: {cfg.datasets.test_mode}")

    print("\n[1/5] Loading dataset and triggering preparation if needed...")
    train_ds, val_ds, test_ds, num_classes = get_dataset(cfg)
    print(f"  ✓ Loaded: {len(train_ds)} train, {len(val_ds)} val, {len(test_ds)} test")
    print(f"  ✓ Number of VenusX classes: {num_classes}")

    print("\n[2/5] Checking prepared files...")
    expected_files = [
        prepared_root / "samples.csv",
        prepared_root / "token_maps.json",
        prepared_root / "metadata.json",
        prepared_root / "train_split.csv",
        prepared_root / "val_split.csv",
        prepared_root / "test_split.csv",
    ]
    for path in expected_files:
        assert path.exists(), f"Missing expected file: {path}"
        print(f"  ✓ {path.name}")
    pdb_dir = prepared_root / "pdb"
    assert pdb_dir.exists() and any(pdb_dir.iterdir()), f"No PDB files found under {pdb_dir}"
    print(f"  ✓ PDB directory populated: {pdb_dir}")

    print("\n[3/5] Verifying metadata and token map...")
    metadata = json.loads((prepared_root / "metadata.json").read_text(encoding="utf-8"))
    token_map = json.loads((prepared_root / "token_maps.json").read_text(encoding="utf-8"))
    assert metadata["target"] == cfg.datasets.target
    assert metadata["split_strategy"] == cfg.datasets.split_strategy
    assert len(token_map["1"]) == num_classes
    print(f"  ✓ source_repo_id={metadata['source_repo_id']}")
    print(f"  ✓ pdb_repo_id={metadata['pdb_repo_id']}")

    print("\n[4/5] Verifying sample fields...")
    sample = train_ds[0]
    assert hasattr(sample, "protein_uid")
    assert hasattr(sample, "residue_target")
    assert sample.y.dtype == torch.long
    print(f"  ✓ Sample name: {sample.name}")
    print(f"  ✓ Protein UID: {sample.protein_uid}")
    print(f"  ✓ Residue target shape: {tuple(sample.residue_target.shape)}")

    print("\n[5/5] Testing DataLoader...")
    loader = create_dataloader(
        train_ds,
        batch_size=min(4, len(train_ds)),
        num_workers=1,
        shuffle=False,
    )
    batch = next(iter(loader))
    print(f"  ✓ Batch graphs: {batch.num_graphs}")
    print(f"  ✓ Batch labels shape: {tuple(batch.y.shape)}")
    print(f"  ✓ Batch residue_target length: {batch.residue_target.shape[0]}")

    print("\n" + "=" * 70)
    print("✅ VENUSX DATASET PREPROCESSING COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    test_venusx_preprocessing()
