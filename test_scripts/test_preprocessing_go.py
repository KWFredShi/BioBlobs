"""
Download and preprocess the ProteinShake GO dataset before training.

Examples:
    python test_scripts/test_preprocessing_go.py
    python test_scripts/test_preprocessing_go.py datasets.go_branch=biological_process
    python test_scripts/test_preprocessing_go.py datasets.test_mode=true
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
from bioblobs.datasets.proteinshake.task_registry import get_prepared_root_name


def _load_target_map(path: Path) -> dict[str, dict[str, object]]:
    target_map: dict[str, dict[str, object]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            target_map[row["pdb_id"]] = row
    return target_map


@hydra.main(config_path="../conf", config_name="test_preprocessing_go", version_base="1.1")
def test_go_preprocessing(cfg: DictConfig):
    print("=" * 70)
    print("GO DATASET PREPROCESSING TEST")
    print("=" * 70)

    dataset_cfg = cfg.datasets
    prepared_root = Path(dataset_cfg.data_dir) / get_prepared_root_name(
        "go",
        dataset_cfg.go_branch,
    )
    split_dir = prepared_root / dataset_cfg.split

    print(f"\nDataset: go ({dataset_cfg.go_branch})")
    print(f"Split: {dataset_cfg.split}")
    print(f"Data dir: {dataset_cfg.data_dir}")
    print(f"Prepared root: {prepared_root}")
    print(f"Test mode: {dataset_cfg.test_mode}")

    print("\n[1/6] Loading dataset and triggering preparation if needed...")
    train_ds, val_ds, test_ds, num_classes = get_dataset(cfg)
    print(f"  ✓ Loaded: {len(train_ds)} train, {len(val_ds)} val, {len(test_ds)} test")
    print(f"  ✓ Number of GO classes: {num_classes}")

    print("\n[2/6] Checking prepared files...")
    expected_files = [
        prepared_root / "dataset_info.json",
        prepared_root / "token_map.json",
        prepared_root / "targets.jsonl",
        split_dir / "train_split.csv",
        split_dir / "val_split.csv",
        split_dir / "test_split.csv",
    ]
    for path in expected_files:
        assert path.exists(), f"Missing expected file: {path}"
        print(f"  ✓ {path.name}")
    pdb_dir = prepared_root / "pdb"
    assert pdb_dir.exists() and any(pdb_dir.iterdir()), f"No PDB files found under {pdb_dir}"
    print(f"  ✓ PDB directory populated: {pdb_dir}")

    print("\n[3/6] Verifying dataset metadata...")
    dataset_info = json.loads((prepared_root / "dataset_info.json").read_text(encoding="utf-8"))
    token_map = json.loads((prepared_root / "token_map.json").read_text(encoding="utf-8"))
    target_map = _load_target_map(prepared_root / "targets.jsonl")
    assert dataset_info["dataset_name"] == "go"
    assert dataset_info["go_branch"] == dataset_cfg.go_branch
    assert dataset_info["problem_type"] == "multi_label"
    assert len(token_map) == num_classes
    print(f"  ✓ problem_type={dataset_info['problem_type']}")
    print(f"  ✓ branch={dataset_info['go_branch']}")

    print("\n[4/6] Verifying sample labels...")
    sample = train_ds[0]
    sample_id = sample.name.lower()
    target_payload = target_map[sample_id]
    expected = torch.zeros(num_classes, dtype=torch.float32)
    for label_id in target_payload["label_ids"]:
        expected[int(label_id)] = 1.0
    assert sample.y.dtype == torch.float32
    assert sample.y.shape == expected.shape
    assert torch.equal(sample.y.cpu(), expected), (
        f"GO label mismatch for {sample_id}: expected {expected.tolist()}, got {sample.y.tolist()}"
    )
    print(f"  ✓ Sample {sample_id} has dense multi-label target of shape {tuple(sample.y.shape)}")

    print("\n[5/6] Verifying graph features...")
    print(f"  node_s: {tuple(sample.node_s.shape)}")
    print(f"  node_v: {tuple(sample.node_v.shape)}")
    print(f"  edge_s: {tuple(sample.edge_s.shape)}")
    print(f"  edge_v: {tuple(sample.edge_v.shape)}")
    assert sample.node_s.shape[1] == 6
    assert sample.node_v.shape[1:] == (3, 3)
    print("  ✓ Feature shapes match GVP expectations")

    print("\n[6/6] Testing DataLoader...")
    loader = create_dataloader(train_ds, batch_size=min(4, len(train_ds)), num_workers=1, shuffle=False)
    batch = next(iter(loader))
    labels = batch.y.view(batch.num_graphs, num_classes)
    assert labels.shape == (batch.num_graphs, num_classes)
    print(f"  ✓ Batch graphs: {batch.num_graphs}")
    print(f"  ✓ Batch labels reshaped to: {tuple(labels.shape)}")

    print("\n" + "=" * 70)
    print("✅ GO DATASET PREPROCESSING COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    test_go_preprocessing()
