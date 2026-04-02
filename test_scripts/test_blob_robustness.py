"""
Tests for blob robustness analysis module.

All tests use synthetic export payloads -- no model inference or real datasets.
"""

import csv
import json
import math
import tempfile
from pathlib import Path
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from bioblobs.analysis.blob_robustness.metrics import (
    compute_all_pairwise_metrics,
    compute_composite_jaccard,
    compute_prediction_agreement,
    compute_top1_agreement,
)
from bioblobs.analysis.blob_robustness.aggregation import (
    aggregate_pairwise_metrics,
    compute_pairwise_robustness,
    compute_prediction_kappa,
    load_seed_exports,
    run_robustness_analysis,
    write_robustness_outputs,
)


# ── Synthetic Data Helpers ────────────────────────────────────────────────


def _make_synthetic_export(
    *,
    protein_id: str = "test_protein",
    assignment_matrix: list,
    hard_blob_index: list,
    attention_weights: list,
    blob_residue_indices: list,
    blob_sizes: list | None = None,
    pred_label_index: int = 0,
    true_label_index: int = 0,
    confidence: float = 0.9,
    num_classes: int = 2,
) -> dict:
    """Build a minimal synthetic protein export for testing."""
    n_valid = len(assignment_matrix)
    k_blobs = len(attention_weights)
    if blob_sizes is None:
        blob_sizes = [len(ri) for ri in blob_residue_indices]

    active_blob_indices = list(range(k_blobs))
    residue_numbers = list(range(10, 10 + n_valid))

    ranked = sorted(range(k_blobs), key=lambda i: attention_weights[i], reverse=True)
    rank_map = {idx: rank + 1 for rank, idx in enumerate(ranked)}

    blobs = []
    for i in range(k_blobs):
        inst_logits = [0.0] * num_classes
        inst_probs = [1.0 / num_classes] * num_classes
        blobs.append({
            "blob_index": i,
            "attention": attention_weights[i],
            "rank": rank_map[i],
            "size": blob_sizes[i],
            "instance_logits": inst_logits,
            "instance_probabilities": inst_probs,
            "residue_indices": blob_residue_indices[i],
            "residue_numbers": [residue_numbers[ri] for ri in blob_residue_indices[i]],
        })

    bag_probs = [0.0] * num_classes
    bag_probs[pred_label_index] = confidence
    remaining = 1.0 - confidence
    for c in range(num_classes):
        if c != pred_label_index:
            bag_probs[c] = remaining / max(num_classes - 1, 1)

    return {
        "schema_version": 1,
        "protein_id": protein_id,
        "input_mode": "dataset",
        "split": "val",
        "checkpoint_path": "/tmp/test.ckpt",
        "config_path": "/tmp/test.yaml",
        "pdb_path": "/tmp/test.pdb",
        "assignment_type": "soft",
        "ranked_blob_indices": [ranked[i] for i in range(k_blobs)],
        "active_blob_indices": active_blob_indices,
        "prediction": {
            "pred_label_index": pred_label_index,
            "pred_label_text": str(pred_label_index),
            "true_label_index": true_label_index,
            "true_label_text": str(true_label_index),
            "bag_logits": bag_probs,
            "bag_probabilities": bag_probs,
            "confidence": confidence,
        },
        "residues": {
            "residue_numbers": residue_numbers,
            "valid_residue_mask": [True] * n_valid,
            "valid_residue_indices": list(range(n_valid)),
        },
        "soft_assignments": assignment_matrix,
        "assignment_matrix": assignment_matrix,
        "hard_blob_index_per_valid_residue": hard_blob_index,
        "blobs": blobs,
        "top_blob_attention": max(attention_weights) if attention_weights else 0.0,
    }


def _make_default_export_pair():
    """Two exports with identical assignments for the same protein."""
    export = _make_synthetic_export(
        protein_id="prot_A",
        assignment_matrix=[
            [0.9, 0.1, 0.0],
            [0.2, 0.7, 0.1],
            [0.1, 0.2, 0.7],
            [0.8, 0.1, 0.1],
        ],
        hard_blob_index=[0, 1, 2, 0],
        attention_weights=[0.5, 0.3, 0.2],
        blob_residue_indices=[[0, 3], [1], [2]],
    )
    return export, export


def _make_permuted_export_pair():
    """Two exports where seed B has blobs permuted (0->2, 1->0, 2->1)."""
    export_a = _make_synthetic_export(
        protein_id="prot_B",
        assignment_matrix=[
            [0.9, 0.1, 0.0],
            [0.1, 0.8, 0.1],
            [0.0, 0.1, 0.9],
            [0.8, 0.1, 0.1],
        ],
        hard_blob_index=[0, 1, 2, 0],
        attention_weights=[0.5, 0.3, 0.2],
        blob_residue_indices=[[0, 3], [1], [2]],
    )
    # Permutation: blob 0 -> col 2, blob 1 -> col 0, blob 2 -> col 1
    export_b = _make_synthetic_export(
        protein_id="prot_B",
        assignment_matrix=[
            [0.1, 0.0, 0.9],
            [0.8, 0.1, 0.1],
            [0.1, 0.9, 0.0],
            [0.1, 0.1, 0.8],
        ],
        hard_blob_index=[2, 0, 1, 2],
        attention_weights=[0.3, 0.2, 0.5],
        blob_residue_indices=[[1], [2], [0, 3]],
    )
    return export_a, export_b


def _make_different_export_pair():
    """Two exports with genuinely different blob assignments."""
    export_a = _make_synthetic_export(
        protein_id="prot_C",
        assignment_matrix=[
            [0.9, 0.1],
            [0.8, 0.2],
            [0.2, 0.8],
            [0.1, 0.9],
        ],
        hard_blob_index=[0, 0, 1, 1],
        attention_weights=[0.6, 0.4],
        blob_residue_indices=[[0, 1], [2, 3]],
    )
    export_b = _make_synthetic_export(
        protein_id="prot_C",
        assignment_matrix=[
            [0.9, 0.1],
            [0.1, 0.9],
            [0.9, 0.1],
            [0.1, 0.9],
        ],
        hard_blob_index=[0, 1, 0, 1],
        attention_weights=[0.7, 0.3],
        blob_residue_indices=[[0, 2], [1, 3]],
    )
    return export_a, export_b


def _make_seed_export_dir(
    root: Path,
    *,
    seed_label: str,
    split: str,
    exports: list[dict],
) -> Path:
    """Create a full export directory structure for one seed."""
    seed_dir = root / seed_label
    split_dir = seed_dir / split
    proteins_dir = split_dir / "proteins"
    proteins_dir.mkdir(parents=True, exist_ok=True)

    index_rows = []
    for export in exports:
        pid = export["protein_id"]
        json_path = proteins_dir / f"{pid}.json"
        with open(json_path, "w") as f:
            json.dump(export, f)
        index_rows.append({
            "protein_id": pid,
            "split": split,
            "json_path": str(json_path),
        })

    with open(split_dir / "index.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["protein_id", "split", "json_path"])
        writer.writeheader()
        writer.writerows(index_rows)

    return seed_dir


# ══════════════════════════════════════════════════════════════════════════
# metrics.py tests
# ══════════════════════════════════════════════════════════════════════════


def test_prediction_agreement_same_label():
    """pred_agree=1.0 when both seeds predict the same label."""
    export_a, export_b = _make_default_export_pair()
    result = compute_prediction_agreement(export_a, export_b)
    assert result["pred_agree"] == 1.0


def test_prediction_agreement_different_label():
    """pred_agree=0.0 when seeds disagree."""
    export_a = _make_synthetic_export(
        protein_id="prot_F",
        assignment_matrix=[[1.0]],
        hard_blob_index=[0],
        attention_weights=[1.0],
        blob_residue_indices=[[0]],
        pred_label_index=0,
    )
    export_b = _make_synthetic_export(
        protein_id="prot_F",
        assignment_matrix=[[1.0]],
        hard_blob_index=[0],
        attention_weights=[1.0],
        blob_residue_indices=[[0]],
        pred_label_index=1,
    )
    result = compute_prediction_agreement(export_a, export_b)
    assert result["pred_agree"] == 0.0


def test_top1_jaccard_identical():
    """top1_jaccard=1.0 when top blobs cover the same residues."""
    export_a, export_b = _make_default_export_pair()
    result = compute_top1_agreement(export_a, export_b)
    assert result["top1_jaccard"] == pytest.approx(1.0, abs=1e-6)


def test_top1_jaccard_permuted():
    """top1_jaccard=1.0 when blobs are permuted but top blob covers same residues."""
    export_a, export_b = _make_permuted_export_pair()
    # A: blob 0 (attn=0.5) has residues {0,3}; B: blob 2 (attn=0.5) has residues {0,3}
    result = compute_top1_agreement(export_a, export_b)
    assert result["top1_jaccard"] == pytest.approx(1.0, abs=1e-6)


def test_top1_jaccard_disjoint():
    """top1_jaccard=0.0 when top blobs cover completely different residues."""
    export_a = _make_synthetic_export(
        protein_id="prot_G",
        assignment_matrix=[[0.9, 0.1, 0.0], [0.0, 0.9, 0.1], [0.0, 0.1, 0.9]],
        hard_blob_index=[0, 1, 2],
        attention_weights=[0.6, 0.3, 0.1],
        blob_residue_indices=[[0], [1], [2]],
    )
    # Top blob in B is blob 2 (attn=0.6) with residue {2}, disjoint from A's {0}
    export_b = _make_synthetic_export(
        protein_id="prot_G",
        assignment_matrix=[[0.9, 0.1, 0.0], [0.0, 0.9, 0.1], [0.0, 0.1, 0.9]],
        hard_blob_index=[0, 1, 2],
        attention_weights=[0.1, 0.3, 0.6],
        blob_residue_indices=[[0], [1], [2]],
    )
    result = compute_top1_agreement(export_a, export_b)
    assert result["top1_jaccard"] == pytest.approx(0.0, abs=1e-6)


def test_top1_jaccard_partial_overlap():
    """top1_jaccard reflects partial overlap of top blob residue sets."""
    export_a = _make_synthetic_export(
        protein_id="prot_H",
        assignment_matrix=[[0.9, 0.1], [0.9, 0.1], [0.1, 0.9]],
        hard_blob_index=[0, 0, 1],
        attention_weights=[0.7, 0.3],
        blob_residue_indices=[[0, 1], [2]],  # top blob: {0, 1}
    )
    export_b = _make_synthetic_export(
        protein_id="prot_H",
        assignment_matrix=[[0.1, 0.9], [0.9, 0.1], [0.9, 0.1]],
        hard_blob_index=[1, 0, 0],
        attention_weights=[0.7, 0.3],
        blob_residue_indices=[[1, 2], [0]],  # top blob: {1, 2}
    )
    result = compute_top1_agreement(export_a, export_b)
    # A top={0,1}, B top={1,2} -> intersection={1}, union={0,1,2} -> 1/3
    assert result["top1_jaccard"] == pytest.approx(1.0 / 3.0, abs=1e-6)


def test_composite_jaccard_identical():
    """composite_jaccard=1.0 for identical blob residue sets."""
    export_a, export_b = _make_default_export_pair()
    result = compute_composite_jaccard(export_a, export_b)
    assert result["composite_jaccard"] == pytest.approx(1.0, abs=1e-6)


def test_composite_jaccard_permuted():
    """composite_jaccard=1.0 when blobs are permuted (same residues overall)."""
    export_a, export_b = _make_permuted_export_pair()
    result = compute_composite_jaccard(export_a, export_b)
    assert result["composite_jaccard"] == pytest.approx(1.0, abs=1e-6)


def test_composite_jaccard_partial_overlap():
    """composite_jaccard reflects partial overlap correctly."""
    # Seed A blobs cover residues {0, 1}, seed B covers {1, 2}
    export_a = _make_synthetic_export(
        protein_id="prot_J",
        assignment_matrix=[[0.9, 0.1], [0.1, 0.9], [0.0, 0.0]],
        hard_blob_index=[0, 1, -1],
        attention_weights=[0.6, 0.4],
        blob_residue_indices=[[0], [1]],
    )
    export_b = _make_synthetic_export(
        protein_id="prot_J",
        assignment_matrix=[[0.0, 0.0], [0.9, 0.1], [0.1, 0.9]],
        hard_blob_index=[-1, 0, 1],
        attention_weights=[0.6, 0.4],
        blob_residue_indices=[[1], [2]],
    )
    result = compute_composite_jaccard(export_a, export_b)
    # A={0,1}, B={1,2} -> intersection={1}, union={0,1,2} -> 1/3
    assert result["composite_jaccard"] == pytest.approx(1.0 / 3.0, abs=1e-6)


def test_composite_jaccard_disjoint():
    """composite_jaccard=0.0 when blob residue sets don't overlap."""
    export_a = _make_synthetic_export(
        protein_id="prot_K",
        assignment_matrix=[[0.9, 0.1], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]],
        hard_blob_index=[0, -1, -1, -1],
        attention_weights=[0.6, 0.4],
        blob_residue_indices=[[0], []],
    )
    export_b = _make_synthetic_export(
        protein_id="prot_K",
        assignment_matrix=[[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.1, 0.9]],
        hard_blob_index=[-1, -1, -1, 1],
        attention_weights=[0.6, 0.4],
        blob_residue_indices=[[], [3]],
    )
    result = compute_composite_jaccard(export_a, export_b)
    assert result["composite_jaccard"] == pytest.approx(0.0, abs=1e-6)


def test_composite_jaccard_empty_blobs():
    """composite_jaccard=NaN when neither seed has any residues in blobs."""
    export_a = _make_synthetic_export(
        protein_id="prot_L",
        assignment_matrix=[[0.0], [0.0]],
        hard_blob_index=[-1, -1],
        attention_weights=[1.0],
        blob_residue_indices=[[]],
    )
    export_b = _make_synthetic_export(
        protein_id="prot_L",
        assignment_matrix=[[0.0], [0.0]],
        hard_blob_index=[-1, -1],
        attention_weights=[1.0],
        blob_residue_indices=[[]],
    )
    result = compute_composite_jaccard(export_a, export_b)
    assert math.isnan(result["composite_jaccard"])


def test_composite_jaccard_topk_truncation():
    """composite_jaccard only considers top-3 blobs by attention."""
    # 5 blobs: top-3 by attention are blobs 0,1,2 with residues {0,1,2,3,4}
    export_a = _make_synthetic_export(
        protein_id="prot_M",
        assignment_matrix=[
            [0.8, 0.1, 0.05, 0.03, 0.02],
            [0.1, 0.8, 0.05, 0.03, 0.02],
            [0.05, 0.1, 0.8, 0.03, 0.02],
            [0.05, 0.1, 0.05, 0.78, 0.02],
            [0.05, 0.1, 0.05, 0.03, 0.77],
        ],
        hard_blob_index=[0, 1, 2, 3, 4],
        attention_weights=[0.4, 0.25, 0.2, 0.1, 0.05],
        blob_residue_indices=[[0], [1], [2], [3], [4]],
    )
    # Same top-3 residues {0,1,2} but different blobs 3,4
    export_b = _make_synthetic_export(
        protein_id="prot_M",
        assignment_matrix=[
            [0.8, 0.1, 0.05, 0.03, 0.02],
            [0.1, 0.8, 0.05, 0.03, 0.02],
            [0.05, 0.1, 0.8, 0.03, 0.02],
            [0.05, 0.1, 0.05, 0.03, 0.77],
            [0.05, 0.1, 0.05, 0.78, 0.02],
        ],
        hard_blob_index=[0, 1, 2, 4, 3],
        attention_weights=[0.4, 0.25, 0.2, 0.05, 0.1],
        blob_residue_indices=[[0], [1], [2], [4], [3]],
    )
    result = compute_composite_jaccard(export_a, export_b)
    # Top-3 in both: residues {0,1,2} -> perfect overlap
    assert result["composite_jaccard"] == pytest.approx(1.0, abs=1e-6)


def test_compute_all_pairwise_metrics_keys():
    """All expected keys are present in composite output."""
    export_a, export_b = _make_default_export_pair()
    result = compute_all_pairwise_metrics(export_a, export_b)
    expected_keys = {
        "protein_id",
        "pred_agree", "confidence_a", "confidence_b", "confidence_diff",
        "pred_label_a", "pred_label_b", "true_label_index",
        "top1_jaccard",
        "composite_jaccard",
    }
    assert expected_keys == set(result.keys()), (
        f"Key mismatch.\n  Missing: {expected_keys - set(result.keys())}\n"
        f"  Extra: {set(result.keys()) - expected_keys}"
    )


# ══════════════════════════════════════════════════════════════════════════
# aggregation.py tests
# ══════════════════════════════════════════════════════════════════════════


def test_load_seed_exports_matches_index():
    """Loaded exports match the protein_ids listed in index.csv."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        exports = [
            _make_synthetic_export(
                protein_id="prot_1",
                assignment_matrix=[[1.0]], hard_blob_index=[0],
                attention_weights=[1.0], blob_residue_indices=[[0]],
            ),
            _make_synthetic_export(
                protein_id="prot_2",
                assignment_matrix=[[1.0]], hard_blob_index=[0],
                attention_weights=[1.0], blob_residue_indices=[[0]],
            ),
        ]
        _make_seed_export_dir(root, seed_label="seed_0", split="val", exports=exports)

        result = load_seed_exports([str(root / "seed_0")], "val")
        assert set(result.keys()) == {"prot_1", "prot_2"}


def test_compute_pairwise_robustness_shape():
    """Output DataFrame has correct number of rows for 3 seeds, N proteins."""
    export_a = _make_synthetic_export(
        protein_id="prot_1",
        assignment_matrix=[[0.9, 0.1], [0.1, 0.9]],
        hard_blob_index=[0, 1],
        attention_weights=[0.6, 0.4],
        blob_residue_indices=[[0], [1]],
    )
    export_b = _make_synthetic_export(
        protein_id="prot_1",
        assignment_matrix=[[0.8, 0.2], [0.2, 0.8]],
        hard_blob_index=[0, 1],
        attention_weights=[0.55, 0.45],
        blob_residue_indices=[[0], [1]],
    )
    export_c = _make_synthetic_export(
        protein_id="prot_1",
        assignment_matrix=[[0.7, 0.3], [0.3, 0.7]],
        hard_blob_index=[0, 1],
        attention_weights=[0.5, 0.5],
        blob_residue_indices=[[0], [1]],
    )

    protein_exports = {"prot_1": [export_a, export_b, export_c]}
    df = compute_pairwise_robustness(protein_exports)
    assert len(df) == 3
    assert "seed_pair" in df.columns


def test_compute_prediction_kappa_perfect():
    """Kappa=1.0 when all seeds predict identically (with multiple classes present)."""
    exports_class0 = []
    exports_class1 = []
    for pid in ["prot_1", "prot_2"]:
        exports_class0.append(_make_synthetic_export(
            protein_id=pid,
            assignment_matrix=[[1.0]], hard_blob_index=[0],
            attention_weights=[1.0], blob_residue_indices=[[0]],
            pred_label_index=0,
        ))
    for pid in ["prot_3", "prot_4"]:
        exports_class1.append(_make_synthetic_export(
            protein_id=pid,
            assignment_matrix=[[1.0]], hard_blob_index=[0],
            attention_weights=[1.0], blob_residue_indices=[[0]],
            pred_label_index=1,
        ))

    protein_exports = {}
    for e in exports_class0 + exports_class1:
        protein_exports[e["protein_id"]] = [e, e, e]

    kappa = compute_prediction_kappa(protein_exports)
    assert kappa["kappa_mean"] == pytest.approx(1.0, abs=1e-6)


def test_aggregate_contains_expected_keys():
    """Aggregate dict has 'overall', 'per_seed_pair', 'num_proteins'."""
    export_a, export_b = _make_default_export_pair()
    protein_exports = {"prot_A": [export_a, export_b]}
    df = compute_pairwise_robustness(protein_exports)
    agg = aggregate_pairwise_metrics(df)
    assert "overall" in agg
    assert "per_seed_pair" in agg
    assert "num_proteins" in agg
    assert agg["num_proteins"] == 1
    # Verify metric keys in aggregate
    assert "pred_agree" in agg["overall"]
    assert "top1_jaccard" in agg["overall"]
    assert "composite_jaccard" in agg["overall"]
    # Verify metadata is excluded from aggregate
    assert "confidence_a" not in agg["overall"]
    assert "pred_label_a" not in agg["overall"]


def test_write_outputs_creates_files():
    """All expected output files are created."""
    with tempfile.TemporaryDirectory() as tmp:
        export_a, export_b = _make_default_export_pair()
        protein_exports = {"prot_A": [export_a, export_b]}
        df = compute_pairwise_robustness(protein_exports)
        agg = aggregate_pairwise_metrics(df)
        kappa = {"kappa_mean": 1.0, "kappa_std": 0.0}

        paths = write_robustness_outputs(df, agg, kappa, tmp)
        for name, path in paths.items():
            assert Path(path).exists(), f"Missing output: {name} at {path}"


def test_run_robustness_analysis_end_to_end():
    """Full pipeline from synthetic exports to output files."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        output_dir = root / "output"

        for seed_idx in range(3):
            exports = [
                _make_synthetic_export(
                    protein_id="prot_1",
                    assignment_matrix=[[0.9, 0.1], [0.1, 0.9]],
                    hard_blob_index=[0, 1],
                    attention_weights=[0.6, 0.4],
                    blob_residue_indices=[[0], [1]],
                    pred_label_index=0,
                ),
                _make_synthetic_export(
                    protein_id="prot_2",
                    assignment_matrix=[[0.8, 0.2], [0.2, 0.8]],
                    hard_blob_index=[0, 1],
                    attention_weights=[0.5, 0.5],
                    blob_residue_indices=[[0], [1]],
                    pred_label_index=1,
                ),
            ]
            _make_seed_export_dir(
                root, seed_label=f"seed_{seed_idx}", split="val", exports=exports,
            )

        export_dirs = [str(root / f"seed_{i}") for i in range(3)]
        summary = run_robustness_analysis(
            export_dirs=export_dirs,
            split="val",
            output_dir=str(output_dir),
        )

        assert summary["num_proteins_shared"] == 2
        assert summary["num_seed_pairs"] == 3
        assert Path(summary["output_files"]["per_protein_metrics"]).exists()
        assert Path(summary["output_files"]["aggregate_summary"]).exists()


def test_run_robustness_analysis_two_seeds():
    """Pipeline works with only 2 seeds."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        output_dir = root / "output"

        for seed_idx in range(2):
            exports = [
                _make_synthetic_export(
                    protein_id="prot_1",
                    assignment_matrix=[[0.9, 0.1], [0.1, 0.9]],
                    hard_blob_index=[0, 1],
                    attention_weights=[0.6, 0.4],
                    blob_residue_indices=[[0], [1]],
                ),
            ]
            _make_seed_export_dir(
                root, seed_label=f"seed_{seed_idx}", split="val", exports=exports,
            )

        export_dirs = [str(root / f"seed_{i}") for i in range(2)]
        summary = run_robustness_analysis(
            export_dirs=export_dirs,
            split="val",
            output_dir=str(output_dir),
        )
        assert summary["num_seed_pairs"] == 1


# ══════════════════════════════════════════════════════════════════════════
# Standalone execution
# ══════════════════════════════════════════════════════════════════════════


if __name__ == "__main__":
    # metrics tests
    test_prediction_agreement_same_label()
    test_prediction_agreement_different_label()
    test_top1_jaccard_identical()
    test_top1_jaccard_permuted()
    test_top1_jaccard_disjoint()
    test_top1_jaccard_partial_overlap()
    test_composite_jaccard_identical()
    test_composite_jaccard_permuted()
    test_composite_jaccard_partial_overlap()
    test_composite_jaccard_disjoint()
    test_composite_jaccard_empty_blobs()
    test_composite_jaccard_topk_truncation()
    test_compute_all_pairwise_metrics_keys()

    # aggregation tests
    test_load_seed_exports_matches_index()
    test_compute_pairwise_robustness_shape()
    test_compute_prediction_kappa_perfect()
    test_aggregate_contains_expected_keys()
    test_write_outputs_creates_files()
    test_run_robustness_analysis_end_to_end()
    test_run_robustness_analysis_two_seeds()

    print("All 20 tests passed.")
