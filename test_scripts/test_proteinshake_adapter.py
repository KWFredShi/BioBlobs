"""Tests for the ProteinShake GO/Pfam adapter path."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from bioblobs.datasets.proteinshake import adapter
from bioblobs.datasets.proteinshake.task_registry import get_prepared_root_name


class _FakeDataset:
    def __init__(self, proteins):
        self._proteins = proteins

    def proteins(self, resolution="atom"):
        assert resolution == "atom"
        for protein in self._proteins:
            yield protein


class _FakeTask:
    def __init__(self, proteins, token_map):
        self.dataset = _FakeDataset(proteins)
        self.token_map = token_map
        self.train_index = [0]
        self.val_index = [1]
        self.test_index = [2]


def _base_cfg(tmp_path: Path, *, dataset_name: str, problem_type: str, go_branch: str | None = None):
    payload = {
        "datasets": {
            "dataset_name": dataset_name,
            "split": "random",
            "split_similarity_threshold": 0.7,
            "data_dir": str(tmp_path),
            "test_mode": False,
            "edge_types": "eps_8",
            "preprocessing": {
                "min_backbone_completion": 0.95,
                "num_workers": 1,
            },
        },
        "tasks": {
            "problem_type": problem_type,
        },
    }
    if go_branch is not None:
        payload["datasets"]["go_branch"] = go_branch
    return OmegaConf.create(payload)


def _go_proteins():
    return [
        {
            "protein": {
                "ID": "GO1",
                "molecular_function": ["GO:MF1"],
                "biological_process": ["GO:BP1"],
                "cellular_component": ["GO:CC1"],
            }
        },
        {
            "protein": {
                "ID": "GO2",
                "molecular_function": ["GO:MF1", "GO:MF2"],
                "biological_process": ["GO:BP2"],
                "cellular_component": ["GO:CC1", "GO:CC2"],
            }
        },
        {
            "protein": {
                "ID": "GO3",
                "molecular_function": ["GO:MF2"],
                "biological_process": ["GO:BP1", "GO:BP2"],
                "cellular_component": ["GO:CC2"],
            }
        },
    ]


def _pfam_proteins():
    return [
        {"protein": {"ID": "PF1", "Pfam": ["PFAM_A"]}},
        {"protein": {"ID": "PF2", "Pfam": ["PFAM_B"]}},
        {"protein": {"ID": "PF3", "Pfam": ["PFAM_A"]}},
    ]


def _touch_pdbs(tasks, num_workers: int) -> None:
    del num_workers
    for _, pdb_path, _ in tasks:
        Path(pdb_path).touch()


def _fake_process_single_pdb(args):
    pdb_id, _pdb_path, target_payload, _min_completion = args
    structure = {
        "name": pdb_id,
        "seq": "AA",
        "coords": [
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]],
            [[0.0, 1.0, 0.0], [1.0, 1.0, 0.0], [2.0, 1.0, 0.0], [3.0, 1.0, 0.0]],
        ],
        "resnum": [1, 2],
        "target_payload": target_payload,
    }
    return structure, None


def test_get_prepared_root_name_variants():
    assert get_prepared_root_name("go", "molecular_function") == "go_molecular_function_proteinshake"
    assert get_prepared_root_name("go", "biological_process") == "go_biological_process_proteinshake"
    assert get_prepared_root_name("go", "cellular_component") == "go_cellular_component_proteinshake"
    assert get_prepared_root_name("pfam") == "pfam_proteinshake"


@pytest.mark.parametrize(
    ("go_branch", "expected_num_classes"),
    [
        ("molecular_function", 2),
        ("biological_process", 2),
        ("cellular_component", 2),
    ],
)
def test_go_adapter_round_trip_serializes_sparse_targets_and_loads_dense_labels(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    go_branch: str,
    expected_num_classes: int,
):
    cfg = _base_cfg(tmp_path, dataset_name="go", problem_type="multi_label", go_branch=go_branch)
    proteins = _go_proteins()

    def _load_task(dataset_name: str, **kwargs):
        assert dataset_name == "go"
        branch = kwargs["branch"]
        labels = sorted({label for protein in proteins for label in protein["protein"][branch]})
        token_map = {label: index for index, label in enumerate(labels)}
        return _FakeTask(proteins, token_map)

    monkeypatch.setattr(adapter, "_load_task", _load_task)
    monkeypatch.setattr(adapter, "_save_pdb_files", _touch_pdbs)
    monkeypatch.setattr(adapter, "_process_single_pdb", _fake_process_single_pdb)

    prepared_root = adapter.ensure_prepared_dataset(cfg)
    targets_path = prepared_root / "targets.jsonl"
    rows = [json.loads(line) for line in targets_path.read_text(encoding="utf-8").splitlines()]
    assert all("label_ids" in row for row in rows)
    assert rows[0]["pdb_id"] == "go1"

    structures, num_classes = adapter.load_prepared_structures(cfg)
    assert num_classes == expected_num_classes
    assert len(structures["train"][0]["label"]) == expected_num_classes
    assert sum(structures["val"][0]["label"]) >= 1.0


def test_pfam_adapter_round_trip_serializes_scalar_targets(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    cfg = _base_cfg(tmp_path, dataset_name="pfam", problem_type="multi_class")
    proteins = _pfam_proteins()

    def _load_task(dataset_name: str, **kwargs):
        del kwargs
        assert dataset_name == "pfam"
        token_map = {"PFAM_A": 0, "PFAM_B": 1}
        return _FakeTask(proteins, token_map)

    monkeypatch.setattr(adapter, "_load_task", _load_task)
    monkeypatch.setattr(adapter, "_save_pdb_files", _touch_pdbs)
    monkeypatch.setattr(adapter, "_process_single_pdb", _fake_process_single_pdb)

    prepared_root = adapter.ensure_prepared_dataset(cfg)
    rows = [
        json.loads(line)
        for line in (prepared_root / "targets.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert all("label_id" in row for row in rows)
    assert rows[0]["label_id"] == 0

    structures, num_classes = adapter.load_prepared_structures(cfg)
    assert num_classes == 2
    assert isinstance(structures["train"][0]["label"], int)
