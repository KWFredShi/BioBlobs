"""
Focused tests for post-hoc blob interpretability export and rendering.
"""

import json
import tempfile
from pathlib import Path
import sys

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from bioblobs.analysis.blob_viewer import render_blob_html, render_blob_summary_html
from bioblobs.analysis.posthoc_blob_interpretability import build_protein_export


def _make_export_payload(
    tmpdir: Path,
    *,
    cluster_presence: torch.Tensor | None = None,
    presence_threshold: float | None = None,
):
    pdb_path = tmpdir / "protein_a.pdb"
    pdb_path.write_text(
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

    export = build_protein_export(
        protein_id="protein_a",
        input_mode="dataset",
        split="test",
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
        pred_label_index=1,
        true_label_index=0,
        label_decoder={0: "label0", 1: "label1"},
        checkpoint_path="/tmp/checkpoint.ckpt",
        config_path="/tmp/config.yaml",
        cluster_presence=cluster_presence,
        presence_threshold=presence_threshold,
    )

    json_path = tmpdir / "protein_a.json"
    json_path.write_text(json.dumps(export, indent=2))
    return export, json_path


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


if __name__ == "__main__":
    test_build_protein_export_preserves_all_blobs()
    test_render_blob_html_respects_top_k()
    test_render_blob_summary_html_respects_top_k()
    test_build_protein_export_filters_inactive_blobs_by_presence()
    print("Post-hoc interpretability tests passed.")
