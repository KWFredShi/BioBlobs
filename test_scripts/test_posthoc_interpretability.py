"""
Focused tests for post-hoc blob interpretability export and rendering.
"""

import csv
import json
import tempfile
from pathlib import Path
import sys

import torch
from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from bioblobs.analysis.blob_viewer import (
    render_blob_html,
    render_blob_summary_html,
)
from bioblobs.analysis.posthoc_blob_interpretability import (
    build_interpretability_browser_bundle,
    build_protein_export,
    export_single_protein_interpretability,
    validate_ec_interpretability_config,
)


def _write_pdb_file(path: Path) -> None:
    path.write_text(
        "\n".join(
            [
                "ATOM      1  CA  ALA A  10      11.000  12.000  13.000  1.00 20.00           C",
                "ATOM      2  CA  ALA A  11      12.000  13.000  14.000  1.00 20.00           C",
                "ATOM      3  CA  ALA A  12      13.000  14.000  15.000  1.00 20.00           C",
                "ATOM      4  CA  ALA A  13      14.000  15.000  16.000  1.00 20.00           C",
                "END",
            ]
        )
    )


def _make_export_payload(
    tmpdir: Path,
    *,
    protein_id: str = "protein_a",
    split: str = "test",
    pred_label_index: int = 1,
    true_label_index: int = 0,
    cluster_presence: torch.Tensor | None = None,
    presence_threshold: float | None = None,
):
    pdb_path = tmpdir / f"{protein_id}.pdb"
    _write_pdb_file(pdb_path)

    export = build_protein_export(
        protein_id=protein_id,
        input_mode="dataset",
        split=split,
        pdb_path=str(pdb_path),
        residue_numbers=[10, 11, 12, 13],
        valid_node_local_indices=torch.tensor([0, 1, 2, 3]),
        assignment_matrix=torch.tensor(
            [
                [0.9, 0.1, 0.0],
                [0.2, 0.7, 0.1],
                [0.1, 0.2, 0.7],
                [0.8, 0.1, 0.1],
            ]
        ),
        assignment_type="soft",
        attention_weights=torch.tensor([0.3, 0.6, 0.1]),
        cluster_mask=torch.tensor([True, True, True]),
        instance_logits=torch.tensor(
            [
                [0.9, 0.1],
                [0.2, 1.0],
                [0.1, 0.4],
            ]
        ),
        instance_probabilities=torch.tensor(
            [
                [0.69, 0.31],
                [0.31, 0.69],
                [0.43, 0.57],
            ]
        ),
        bag_logits=torch.tensor([0.2, 1.4]),
        bag_probabilities=torch.tensor([0.23, 0.77]),
        pred_label_index=pred_label_index,
        true_label_index=true_label_index,
        label_decoder={0: "label0", 1: "label1"},
        checkpoint_path="/tmp/checkpoint.ckpt",
        config_path="/tmp/config.yaml",
        cluster_presence=cluster_presence,
        presence_threshold=presence_threshold,
    )

    json_path = tmpdir / f"{protein_id}.json"
    json_path.write_text(json.dumps(export, indent=2))
    return export, json_path


def _write_split_export_artifacts(
    output_dir: Path,
    split: str,
    protein_ids: list[str],
) -> None:
    split_dir = output_dir / split
    proteins_dir = split_dir / "proteins"
    proteins_dir.mkdir(parents=True, exist_ok=True)

    index_rows = []
    for idx, protein_id in enumerate(protein_ids):
        export, _ = _make_export_payload(
            proteins_dir,
            protein_id=protein_id,
            split=split,
            pred_label_index=1,
            true_label_index=0,
        )
        json_path = proteins_dir / f"{protein_id}.json"
        index_rows.append(
            {
                "protein_id": protein_id,
                "split": split,
                "json_path": str(json_path),
            }
        )

    with open(split_dir / "index.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["protein_id", "split", "json_path"])
        writer.writeheader()
        writer.writerows(index_rows)


def test_build_protein_export_preserves_all_blobs():
    with tempfile.TemporaryDirectory() as tmp:
        export, _ = _make_export_payload(Path(tmp))

        assert len(export["blobs"]) == 3
        assert export["ranked_blob_indices"] == [1, 0, 2]

        ranks = {blob["blob_index"]: blob["rank"] for blob in export["blobs"]}
        assert ranks == {0: 2, 1: 1, 2: 3}

        residues = {blob["blob_index"]: blob["residue_numbers"] for blob in export["blobs"]}
        assert residues[0] == [10, 13]
        assert residues[1] == [11, 12]
        assert residues[2] == []


def test_render_blob_html_respects_top_k():
    with tempfile.TemporaryDirectory() as tmp:
        _, json_path = _make_export_payload(Path(tmp))

        html_doc = render_blob_html(str(json_path), top_k_blobs=2)
        assert "protein_a" in html_doc
        assert '"rank": 1' in html_doc
        assert '"rank": 2' in html_doc
        assert '"residue_numbers": [11, 12]' in html_doc
        assert '"residue_numbers": [10, 13]' in html_doc
        assert '"residue_numbers": []' not in html_doc

        html_all = render_blob_html(str(json_path), top_k_blobs=None)
        assert '"residue_numbers": []' in html_all


def test_render_blob_summary_html_respects_top_k():
    with tempfile.TemporaryDirectory() as tmp:
        _, json_path = _make_export_payload(Path(tmp))

        summary_html = render_blob_summary_html(str(json_path), top_k_blobs=2)
        assert "label1" in summary_html
        assert ">1</td><td>1</td>" in summary_html
        assert ">2</td><td>0</td>" in summary_html
        assert ">3</td><td>2</td>" not in summary_html


def test_build_protein_export_filters_inactive_blobs_by_presence():
    with tempfile.TemporaryDirectory() as tmp:
        export, _ = _make_export_payload(
            Path(tmp),
            cluster_presence=torch.tensor([0.9, 0.7, 0.2]),
            presence_threshold=0.5,
        )

        assert export["active_blob_indices"] == [0, 1]
        assert export["ranked_blob_indices"] == [1, 0]
        assert len(export["blobs"]) == 2

        residues = {blob["blob_index"]: blob["residue_numbers"] for blob in export["blobs"]}
        assert residues[0] == [10, 13]
        assert residues[1] == [11, 12]
        assert export["hard_blob_index_per_valid_residue"] == [0, 1, 1, 0]


def test_validate_ec_interpretability_config_rejects_non_ec():
    cfg = OmegaConf.create(
        {
            "datasets": {
                "dataset_name": "go",
                "data_dir": "/tmp/data",
            },
            "tasks": {
                "problem_type": "multi_class",
            },
        }
    )

    try:
        validate_ec_interpretability_config(cfg)
    except ValueError as exc:
        assert "ec_proteinshake" in str(exc)
    else:
        raise AssertionError("Expected non-EC interpretability config to be rejected")


def test_export_single_protein_interpretability_is_disabled():
    try:
        export_single_protein_interpretability(
            checkpoint_path="/tmp/model.ckpt",
            config_path="/tmp/config.yaml",
            pdb_path="/tmp/sample.pdb",
            output_dir="/tmp/out",
        )
    except ValueError as exc:
        assert "disabled" in str(exc)
    else:
        raise AssertionError("Expected single-protein export to be disabled")


def test_build_browser_bundle_is_deterministic_and_capped():
    with tempfile.TemporaryDirectory() as tmp:
        output_dir = Path(tmp)
        _write_split_export_artifacts(
            output_dir,
            "train",
            [f"train_{idx:03d}" for idx in range(105)],
        )
        _write_split_export_artifacts(
            output_dir,
            "val",
            [f"val_{idx:03d}" for idx in range(7)],
        )

        first = build_interpretability_browser_bundle(
            str(output_dir),
            splits=["train", "val"],
            sample_size=100,
            sample_seed=17,
        )
        first_manifest = json.loads(Path(first["manifest_path"]).read_text())
        first_train_ids = [
            entry["protein_id"] for entry in first_manifest["splits"]["train"]
        ]

        second = build_interpretability_browser_bundle(
            str(output_dir),
            splits=["train", "val"],
            sample_size=100,
            sample_seed=17,
        )
        second_manifest = json.loads(Path(second["manifest_path"]).read_text())
        second_train_ids = [
            entry["protein_id"] for entry in second_manifest["splits"]["train"]
        ]

        assert first_train_ids == second_train_ids
        assert len(first_manifest["splits"]["train"]) == 100
        assert len(first_manifest["splits"]["val"]) == 7


def test_build_browser_bundle_creates_relative_assets_and_html():
    with tempfile.TemporaryDirectory() as tmp:
        output_dir = Path(tmp)
        _write_split_export_artifacts(output_dir, "train", ["train_a", "train_b"])
        _write_split_export_artifacts(output_dir, "val", ["val_a"])

        bundle = build_interpretability_browser_bundle(
            str(output_dir),
            splits=["train", "val"],
            sample_size=100,
            sample_seed=0,
        )

        browser_dir = Path(bundle["browser_dir"])
        manifest = json.loads(Path(bundle["manifest_path"]).read_text())
        html_doc = Path(bundle["index_html"]).read_text()

        assert set(manifest["splits"].keys()) == {"train", "val"}
        entry = manifest["splits"]["train"][0]
        assert entry["protein_id"] == "train_a"
        assert "true_label" in entry
        assert "predicted_label" in entry
        assert "confidence" in entry
        assert "blobs" in entry
        assert not Path(entry["pdb_url"]).is_absolute()
        assert (browser_dir / entry["pdb_url"]).exists()

        assert (browser_dir / "index.html").exists()
        assert (browser_dir / "manifest.json").exists()
        assert 'id="split-select"' in html_doc
        assert "PDB ID" in html_doc
        assert "Original Label" in html_doc
        assert "Predicted Label" in html_doc
        assert "Blob Importance" in html_doc


if __name__ == "__main__":
    test_build_protein_export_preserves_all_blobs()
    test_render_blob_html_respects_top_k()
    test_render_blob_summary_html_respects_top_k()
    test_build_protein_export_filters_inactive_blobs_by_presence()
    test_validate_ec_interpretability_config_rejects_non_ec()
    test_export_single_protein_interpretability_is_disabled()
    test_build_browser_bundle_is_deterministic_and_capped()
    test_build_browser_bundle_creates_relative_assets_and_html()
    print("Post-hoc interpretability tests passed.")
