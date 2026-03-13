"""Unit tests for the VenusX site-fragment dataset integration."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from bioblobs.datasets import create_dataloader
from bioblobs.datasets.esm2_cache import (
    get_esm2_split_cache_dir,
    prepare_esm2_embedding_cache,
)
from bioblobs.datasets.proteinshake_dataset import get_dataset
from bioblobs.datasets.venusx_dataset import (
    ensure_prepared_dataset,
    get_prepared_dataset_root,
    load_prepared_structures,
)


def _base_cfg(tmp_path: Path, *, strict_alignment: bool = False, test_mode: bool = False):
    return OmegaConf.create(
        {
            "datasets": {
                "dataset_name": "venusx_site_fragment",
                "target": "Act",
                "split_strategy": "MF50",
                "split": "MF50",
                "data_dir": str(tmp_path),
                "hf_cache_dir": str(tmp_path / "hf_cache"),
                "download_mode": "reuse_dataset_if_exists",
                "source_repo_id": None,
                "pdb_repo_id": None,
                "test_mode": test_mode,
                "edge_types": "eps_8",
                "preprocessing": {
                    "min_backbone_completion": 0.95,
                    "num_workers": 1,
                    "strict_alignment": strict_alignment,
                },
            },
            "tasks": {
                "problem_type": "multi_class",
            },
            "encoders": {
                "name": "gvp",
                "_target_": "bioblobs.modules.encoders.gvp_encoder.GVP_encoder",
                "node_in_dim": [6, 3],
                "node_h_dim": [100, 16],
                "edge_in_dim": [32, 1],
                "edge_h_dim": [32, 1],
                "num_layers": 3,
                "drop_rate": 0.1,
                "pooling": "sum",
                "seq_in": False,
                "num_rbf": 16,
                "num_positional_embeddings": 16,
            },
            "partitioners": {
                "enabled": False,
            },
            "codebooks": {
                "enabled": False,
            },
        }
    )


def _fake_hf_dataset():
    return {
        "train": [
            {
                "uid": "UID1",
                "interpro_id": "IPR1",
                "seq_full": "ACDE",
                "seq_fragment": "AC|DE",
                "start": "1|3",
                "end": "2|4",
                "label": [1, 0, 1, 0],
                "interpro_label": 0,
            },
            {
                "uid": "UID1",
                "interpro_id": "IPR2",
                "seq_full": "ACDE",
                "seq_fragment": "CD",
                "start": 2,
                "end": 3,
                "label": [0, 1, 0, 1],
                "interpro_label": 1,
            },
        ],
        "validation": [
            {
                "uid": "UID2",
                "interpro_id": "IPR1",
                "seq_full": "ACDE",
                "seq_fragment": "AC",
                "start": 1,
                "end": 2,
                "label": [1, 1, 0, 0],
                "interpro_label": 0,
            }
        ],
        "test": [
            {
                "uid": "UID3",
                "interpro_id": "IPR2",
                "seq_full": "ACDE",
                "seq_fragment": "DE",
                "start": 3,
                "end": 4,
                "label": [0, 0, 1, 1],
                "interpro_label": 1,
            }
        ],
    }


def _fake_coords():
    return [
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]],
        [[0.0, 1.0, 0.0], [1.0, 1.0, 0.0], [2.0, 1.0, 0.0], [3.0, 1.0, 0.0]],
        [[0.0, 2.0, 0.0], [1.0, 2.0, 0.0], [2.0, 2.0, 0.0], [3.0, 2.0, 0.0]],
        [[0.0, 3.0, 0.0], [1.0, 3.0, 0.0], [2.0, 3.0, 0.0], [3.0, 3.0, 0.0]],
    ]


def _fake_process_single_pdb(args):
    uid, _pdb_path, target_payload, _min_completion = args
    structure = {
        "name": uid,
        "seq": "ACDE",
        "coords": _fake_coords(),
        "resnum": [1, 2, 3, 4],
        "target_payload": target_payload,
    }
    return structure, None


def test_ensure_prepared_dataset_writes_expected_files(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    cfg = _base_cfg(tmp_path)
    download_calls: list[tuple[str, str]] = []

    def _download(_repo_id: str, *, filename: str, cache_dir: str | None):
        del cache_dir
        download_calls.append((_repo_id, filename))
        cached_path = tmp_path / "downloads" / Path(filename).name
        cached_path.parent.mkdir(parents=True, exist_ok=True)
        cached_path.write_text(f"PDB for {filename}\n", encoding="utf-8")
        return str(cached_path)

    monkeypatch.setattr(
        "bioblobs.datasets.venusx_dataset._load_hf_dataset",
        lambda repo_id, *, cache_dir, download_mode: _fake_hf_dataset(),
    )
    monkeypatch.setattr(
        "bioblobs.datasets.venusx_dataset._list_repo_files",
        lambda repo_id, *, cache_dir: ["UID1.pdb", "UID2.pdb", "UID3.pdb"],
    )
    monkeypatch.setattr("bioblobs.datasets.venusx_dataset._hf_hub_download", _download)

    prepared_root = ensure_prepared_dataset(cfg)

    assert prepared_root == get_prepared_dataset_root(cfg.datasets)
    assert (prepared_root / "samples.csv").exists()
    assert (prepared_root / "token_maps.json").exists()
    assert (prepared_root / "metadata.json").exists()
    assert (prepared_root / "train_split.csv").exists()
    assert (prepared_root / "val_split.csv").exists()
    assert (prepared_root / "test_split.csv").exists()
    assert (prepared_root / "pdb" / "UID1.pdb").exists()

    samples_df = pd.read_csv(prepared_root / "samples.csv")
    assert list(samples_df.columns) == [
        "sample_id",
        "protein_uid",
        "split",
        "target",
        "split_strategy",
        "source_repo_id",
        "pdb_repo_id",
        "interpro_id",
        "interpro_label",
        "source_interpro_label",
        "seq_full",
        "seq_fragment",
        "fragment_start",
        "fragment_end",
        "residue_label",
    ]
    assert sorted(samples_df["sample_id"].tolist()) == [
        "UID1__IPR1",
        "UID1__IPR2",
        "UID2__IPR1",
        "UID3__IPR2",
    ]
    manifests = {
        split_name: Path(prepared_root / f"{split_name}_split.csv").read_text(encoding="utf-8")
        for split_name in ("train", "val", "test")
    }
    assert "UID1__IPR1" in manifests["train"]
    assert "UID2__IPR1" in manifests["val"]
    assert "UID3__IPR2" in manifests["test"]

    token_map = json.loads((prepared_root / "token_maps.json").read_text(encoding="utf-8"))
    metadata = json.loads((prepared_root / "metadata.json").read_text(encoding="utf-8"))
    assert token_map == {"1": {"IPR1": 0, "IPR2": 1}}
    assert metadata["source_repo_id"] == "AI4Protein/VenusX_Res_Act_MF50"
    assert metadata["pdb_repo_id"] == "AI4Protein/VenusX_Act_AlphaFold2_PDB"
    assert len(download_calls) == 3


def test_ensure_prepared_dataset_extracts_pdbs_from_archive_repo(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    cfg = _base_cfg(tmp_path)
    archive_path = tmp_path / "downloads" / "VenusX_Act_AlphaFold2_PDB.zip"
    archive_path.parent.mkdir(parents=True, exist_ok=True)

    with ZipFile(archive_path, "w") as archive:
        archive.writestr("alphafold2_pdb/IPR1_UID1.pdb", "PDB UID1\n")
        archive.writestr("alphafold2_pdb/IPR1_UID2.pdb", "PDB UID2\n")
        archive.writestr("alphafold2_pdb/IPR2_UID3.pdb", "PDB UID3\n")

    monkeypatch.setattr(
        "bioblobs.datasets.venusx_dataset._load_hf_dataset",
        lambda repo_id, *, cache_dir, download_mode: _fake_hf_dataset(),
    )
    monkeypatch.setattr(
        "bioblobs.datasets.venusx_dataset._list_repo_files",
        lambda repo_id, *, cache_dir: ["VenusX_Act_AlphaFold2_PDB.zip"],
    )
    monkeypatch.setattr(
        "bioblobs.datasets.venusx_dataset._hf_hub_download",
        lambda repo_id, *, filename, cache_dir: str(archive_path),
    )

    prepared_root = ensure_prepared_dataset(cfg)

    assert (prepared_root / "pdb" / "UID1.pdb").read_text(encoding="utf-8") == "PDB UID1\n"
    assert (prepared_root / "pdb" / "UID2.pdb").read_text(encoding="utf-8") == "PDB UID2\n"
    assert (prepared_root / "pdb" / "UID3.pdb").read_text(encoding="utf-8") == "PDB UID3\n"


def test_ensure_prepared_dataset_reindexes_sparse_source_labels(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    cfg = _base_cfg(tmp_path)
    bad_dataset = _fake_hf_dataset()
    bad_dataset["train"][0]["interpro_label"] = 10
    bad_dataset["train"][1]["interpro_label"] = 30
    bad_dataset["validation"][0]["interpro_label"] = 10
    bad_dataset["test"][0]["interpro_label"] = 30

    monkeypatch.setattr(
        "bioblobs.datasets.venusx_dataset._load_hf_dataset",
        lambda repo_id, *, cache_dir, download_mode: bad_dataset,
    )
    monkeypatch.setattr(
        "bioblobs.datasets.venusx_dataset._list_repo_files",
        lambda repo_id, *, cache_dir: ["UID1.pdb", "UID2.pdb", "UID3.pdb"],
    )
    monkeypatch.setattr(
        "bioblobs.datasets.venusx_dataset._hf_hub_download",
        lambda repo_id, *, filename, cache_dir: str(tmp_path / "downloads" / Path(filename).name),
    )

    for uid in ("UID1", "UID2", "UID3"):
        download_path = tmp_path / "downloads" / f"{uid}.pdb"
        download_path.parent.mkdir(parents=True, exist_ok=True)
        download_path.write_text("PDB\n", encoding="utf-8")

    prepared_root = ensure_prepared_dataset(cfg)
    token_map = json.loads((prepared_root / "token_maps.json").read_text(encoding="utf-8"))
    samples_df = pd.read_csv(prepared_root / "samples.csv")

    assert token_map == {"1": {"IPR1": 0, "IPR2": 1}}
    assert sorted(samples_df["source_interpro_label"].unique().tolist()) == [10, 30]
    assert sorted(samples_df["interpro_label"].unique().tolist()) == [0, 1]


def test_ensure_prepared_dataset_rejects_non_bijective_label_mapping(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    cfg = _base_cfg(tmp_path)
    bad_dataset = _fake_hf_dataset()
    bad_dataset["train"][1]["interpro_id"] = "IPR1"

    monkeypatch.setattr(
        "bioblobs.datasets.venusx_dataset._load_hf_dataset",
        lambda repo_id, *, cache_dir, download_mode: bad_dataset,
    )

    with pytest.raises(ValueError, match="maps to multiple class indices"):
        ensure_prepared_dataset(cfg)


def test_get_dataset_exposes_venusx_metadata_and_labels(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    cfg = _base_cfg(tmp_path)

    monkeypatch.setattr(
        "bioblobs.datasets.venusx_dataset._load_hf_dataset",
        lambda repo_id, *, cache_dir, download_mode: _fake_hf_dataset(),
    )
    monkeypatch.setattr(
        "bioblobs.datasets.venusx_dataset._list_repo_files",
        lambda repo_id, *, cache_dir: ["UID1.pdb", "UID2.pdb", "UID3.pdb"],
    )
    monkeypatch.setattr(
        "bioblobs.datasets.venusx_dataset._hf_hub_download",
        lambda repo_id, *, filename, cache_dir: str(tmp_path / "downloads" / Path(filename).name),
    )
    monkeypatch.setattr(
        "bioblobs.datasets.venusx_dataset._process_single_pdb",
        _fake_process_single_pdb,
    )

    for uid in ("UID1", "UID2", "UID3"):
        download_path = tmp_path / "downloads" / f"{uid}.pdb"
        download_path.parent.mkdir(parents=True, exist_ok=True)
        download_path.write_text("PDB\n", encoding="utf-8")

    train_ds, val_ds, test_ds, num_classes = get_dataset(cfg)

    assert num_classes == 2
    assert len(train_ds) == 2
    assert len(val_ds) == 1
    assert len(test_ds) == 1

    sample = train_ds[0]
    assert sample.name == "UID1__IPR1"
    assert sample.sample_id == "UID1__IPR1"
    assert sample.protein_uid == "UID1"
    assert sample.interpro_id == "IPR1"
    assert sample.source_interpro_label == 0
    assert sample.fragment_start == "1|3"
    assert sample.fragment_end == "2|4"
    assert sample.y.dtype == torch.long
    assert sample.y.item() == 0
    assert torch.equal(sample.residue_target.cpu(), torch.tensor([1.0, 0.0, 1.0, 0.0]))

    loader = create_dataloader(train_ds, batch_size=2, num_workers=0, shuffle=False)
    batch = next(iter(loader))
    assert list(batch.name) == ["UID1__IPR1", "UID1__IPR2"]
    assert list(batch.protein_uid) == ["UID1", "UID1"]
    assert batch.residue_target.shape[0] == 8


def test_load_prepared_structures_skips_bad_projection_when_not_strict(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    cfg = _base_cfg(tmp_path, strict_alignment=False)

    monkeypatch.setattr(
        "bioblobs.datasets.venusx_dataset._load_hf_dataset",
        lambda repo_id, *, cache_dir, download_mode: _fake_hf_dataset(),
    )
    monkeypatch.setattr(
        "bioblobs.datasets.venusx_dataset._list_repo_files",
        lambda repo_id, *, cache_dir: ["UID1.pdb", "UID2.pdb", "UID3.pdb"],
    )
    monkeypatch.setattr(
        "bioblobs.datasets.venusx_dataset._hf_hub_download",
        lambda repo_id, *, filename, cache_dir: str(tmp_path / "downloads" / Path(filename).name),
    )

    def _bad_process_single_pdb(args):
        uid, _pdb_path, target_payload, _min_completion = args
        return {
            "name": uid,
            "seq": "ACDE",
            "coords": _fake_coords(),
            "resnum": [1, 5],
            "target_payload": target_payload,
        }, None

    monkeypatch.setattr(
        "bioblobs.datasets.venusx_dataset._process_single_pdb",
        _bad_process_single_pdb,
    )

    for uid in ("UID1", "UID2", "UID3"):
        download_path = tmp_path / "downloads" / f"{uid}.pdb"
        download_path.parent.mkdir(parents=True, exist_ok=True)
        download_path.write_text("PDB\n", encoding="utf-8")

    base_path = ensure_prepared_dataset(cfg)
    structures, num_classes = load_prepared_structures(cfg)

    assert num_classes == 2
    assert structures["train"] == []
    metadata = json.loads((base_path / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["load_summary"]["skipped_projection_samples"] == 4


def test_prepare_esm2_embedding_cache_uses_protein_uid_for_venusx(tmp_path: Path):
    cfg = OmegaConf.create(
        {
            "datasets": {
                "dataset_name": "venusx_site_fragment",
                "target": "Act",
                "split_strategy": "MF50",
                "data_dir": str(tmp_path),
            },
            "encoders": {
                "cache_dir": "esm2_cache",
                "model_name": "facebook/esm2_t6_8M_UR50D",
                "repr_layer": -1,
                "window_size": 1022,
                "window_overlap": 128,
                "max_batch_tokens": 2048,
                "cache_dtype": "float32",
                "overwrite_cache": False,
                "precompute_missing": False,
            },
        }
    )

    split_cache_dir = get_esm2_split_cache_dir(cfg, "train")
    split_cache_dir.mkdir(parents=True, exist_ok=True)
    expected_cache_path = split_cache_dir / "UID1.pt"
    torch.save(torch.ones((4, 2)), expected_cache_path)

    structures = [{"name": "UID1__IPR1", "protein_uid": "UID1", "seq": "ACDE"}]
    prepare_esm2_embedding_cache(structures, cfg, "train")

    assert structures[0]["esm2_cache_path"] == str(expected_cache_path)
