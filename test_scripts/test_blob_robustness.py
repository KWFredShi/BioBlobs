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

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from bioblobs.analysis.blob_robustness.matching import (
    BlobMatching,
    build_hard_partition_vector,
    build_soft_assignment_matrix,
    hungarian_match_blobs,
    _build_overlap_cost_matrix,
)
from bioblobs.analysis.blob_robustness.metrics import (
    compute_all_pairwise_metrics,
    compute_attention_rank_correlation,
    compute_blob_geometry_consistency,
    compute_partition_similarity,
    compute_prediction_agreement,
    compute_seed_residue_overlap,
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
    """Build a minimal synthetic protein export for testing.

    Args:
        assignment_matrix: (N_valid, K) soft assignments.
        hard_blob_index: (N_valid,) hard blob assignment per residue.
        attention_weights: (K,) MIL attention per blob.
        blob_residue_indices: list of lists, residue indices per blob.
        blob_sizes: optional explicit sizes; derived from blob_residue_indices if None.
        pred_label_index: predicted class.
        true_label_index: ground truth class.
        confidence: prediction confidence.
        num_classes: number of classes.
    """
    n_valid = len(assignment_matrix)
    k_blobs = len(attention_weights)
    if blob_sizes is None:
        blob_sizes = [len(ri) for ri in blob_residue_indices]

    active_blob_indices = list(range(k_blobs))
    residue_numbers = list(range(10, 10 + n_valid))

    # Sort blobs by attention descending for rank assignment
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
# matching.py tests
# ══════════════════════════════════════════════════════════════════════════


def test_build_soft_assignment_matrix_shape():
    """Extracted matrix shape matches active blob count."""
    export = _make_synthetic_export(
        assignment_matrix=[[0.9, 0.1, 0.0], [0.1, 0.2, 0.7]],
        hard_blob_index=[0, 2],
        attention_weights=[0.5, 0.3, 0.2],
        blob_residue_indices=[[0], [], [1]],
    )
    mat = build_soft_assignment_matrix(export)
    assert mat.shape == (2, 3)


def test_build_hard_partition_vector_labels():
    """Hard partition vector assigns residues to correct local indices."""
    export = _make_synthetic_export(
        assignment_matrix=[[0.9, 0.1], [0.1, 0.9], [0.5, 0.5]],
        hard_blob_index=[0, 1, 0],
        attention_weights=[0.6, 0.4],
        blob_residue_indices=[[0, 2], [1]],
    )
    labels = build_hard_partition_vector(export)
    np.testing.assert_array_equal(labels, [0, 1, 0])


def test_build_hard_partition_vector_unassigned():
    """Residues with hard_blob_index=-1 get label -1."""
    export = _make_synthetic_export(
        assignment_matrix=[[0.9, 0.1], [0.0, 0.0], [0.1, 0.9]],
        hard_blob_index=[0, -1, 1],
        attention_weights=[0.6, 0.4],
        blob_residue_indices=[[0], [2]],
    )
    labels = build_hard_partition_vector(export)
    assert labels[1] == -1
    assert labels[0] == 0
    assert labels[2] == 1


def test_cost_matrix_identical_assignments():
    """Identical soft assignments produce zero cost on diagonal."""
    soft = np.array([[0.9, 0.1], [0.1, 0.9]], dtype=np.float64)
    cost = _build_overlap_cost_matrix(soft, soft)
    np.testing.assert_allclose(cost[0, 0], 0.0, atol=1e-10)
    np.testing.assert_allclose(cost[1, 1], 0.0, atol=1e-10)


def test_cost_matrix_disjoint_assignments():
    """Completely disjoint soft assignments produce cost 1.0."""
    soft_a = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
    soft_b = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
    cost = _build_overlap_cost_matrix(soft_a, soft_b)
    # a[:,0]=[1,0], b[:,0]=[0,1] -> min=[0,0], max=[1,1] -> jaccard=0 -> cost=1
    np.testing.assert_allclose(cost[0, 0], 1.0, atol=1e-10)
    np.testing.assert_allclose(cost[1, 1], 1.0, atol=1e-10)
    # a[:,0]=[1,0], b[:,1]=[1,0] -> min=[1,0], max=[1,0] -> jaccard=1 -> cost=0
    np.testing.assert_allclose(cost[0, 1], 0.0, atol=1e-10)


def test_hungarian_match_identical_exports():
    """Matching identical exports produces identity mapping."""
    export_a, export_b = _make_default_export_pair()
    matching = hungarian_match_blobs(export_a, export_b)
    assert matching.protein_id == "prot_A"
    # Identity: blob i in A matches blob i in B
    np.testing.assert_array_equal(
        np.sort(matching.seed_a_blob_indices),
        np.sort(matching.seed_b_blob_indices),
    )
    assert matching.num_unmatched_a == 0
    assert matching.num_unmatched_b == 0


def test_hungarian_match_permuted_blobs():
    """Matching permuted blob columns recovers the correct alignment."""
    export_a, export_b = _make_permuted_export_pair()
    matching = hungarian_match_blobs(export_a, export_b)
    # Permutation: A's blob 0 should match B's blob 2, etc.
    match_dict = dict(zip(
        matching.seed_a_blob_indices.tolist(),
        matching.seed_b_blob_indices.tolist(),
    ))
    assert match_dict[0] == 2, f"A blob 0 should match B blob 2, got {match_dict[0]}"
    assert match_dict[1] == 0, f"A blob 1 should match B blob 0, got {match_dict[1]}"
    assert match_dict[2] == 1, f"A blob 2 should match B blob 1, got {match_dict[2]}"


def test_hungarian_match_different_blob_counts():
    """Matching works when K_a != K_b."""
    export_a = _make_synthetic_export(
        protein_id="prot_D",
        assignment_matrix=[[0.9, 0.1], [0.1, 0.9]],
        hard_blob_index=[0, 1],
        attention_weights=[0.6, 0.4],
        blob_residue_indices=[[0], [1]],
    )
    export_b = _make_synthetic_export(
        protein_id="prot_D",
        assignment_matrix=[[0.9, 0.05, 0.05], [0.1, 0.8, 0.1]],
        hard_blob_index=[0, 1],
        attention_weights=[0.5, 0.3, 0.2],
        blob_residue_indices=[[0], [1], []],
    )
    matching = hungarian_match_blobs(export_a, export_b)
    assert len(matching.seed_a_blob_indices) == 2  # min(2, 3)
    assert matching.num_unmatched_b == 1


def test_hungarian_match_rejects_mismatched_residues():
    """Matching exports with different valid residue counts raises ValueError."""
    export_a = _make_synthetic_export(
        protein_id="prot_E",
        assignment_matrix=[[0.9, 0.1], [0.1, 0.9]],
        hard_blob_index=[0, 1],
        attention_weights=[0.6, 0.4],
        blob_residue_indices=[[0], [1]],
    )
    export_b = _make_synthetic_export(
        protein_id="prot_E",
        assignment_matrix=[[0.9, 0.1], [0.1, 0.9], [0.5, 0.5]],
        hard_blob_index=[0, 1, 0],
        attention_weights=[0.6, 0.4],
        blob_residue_indices=[[0, 2], [1]],
    )
    with pytest.raises(ValueError, match="valid residue count mismatch"):
        hungarian_match_blobs(export_a, export_b)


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


def test_partition_similarity_identical():
    """NMI=1.0 and ARI=1.0 for identical partitions."""
    export_a, export_b = _make_default_export_pair()
    result = compute_partition_similarity(export_a, export_b)
    assert result["nmi"] == pytest.approx(1.0, abs=1e-6)
    assert result["ari"] == pytest.approx(1.0, abs=1e-6)


def test_partition_similarity_permuted():
    """NMI=1.0 and ARI=1.0 for partitions that differ only by label permutation."""
    export_a, export_b = _make_permuted_export_pair()
    result = compute_partition_similarity(export_a, export_b)
    assert result["nmi"] == pytest.approx(1.0, abs=1e-6)
    assert result["ari"] == pytest.approx(1.0, abs=1e-6)


def test_partition_similarity_different():
    """NMI and ARI are below 1.0 for genuinely different partitions."""
    export_a, export_b = _make_different_export_pair()
    result = compute_partition_similarity(export_a, export_b)
    assert result["nmi"] < 1.0
    assert result["ari"] < 1.0


def test_attention_rank_correlation_identical():
    """Spearman=1.0 when attention rankings are identical."""
    export_a, export_b = _make_default_export_pair()
    result = compute_attention_rank_correlation(export_a, export_b)
    assert result["spearman_rho"] == pytest.approx(1.0, abs=1e-6)
    assert result["top1_agree"] == 1.0


def test_attention_rank_correlation_reversed():
    """Spearman=-1.0 when attention rankings are perfectly reversed."""
    export_a = _make_synthetic_export(
        protein_id="prot_G",
        assignment_matrix=[[0.9, 0.1, 0.0], [0.0, 0.9, 0.1], [0.0, 0.1, 0.9]],
        hard_blob_index=[0, 1, 2],
        attention_weights=[0.6, 0.3, 0.1],
        blob_residue_indices=[[0], [1], [2]],
    )
    # Same blobs (so Hungarian maps identity) but reversed attention
    export_b = _make_synthetic_export(
        protein_id="prot_G",
        assignment_matrix=[[0.9, 0.1, 0.0], [0.0, 0.9, 0.1], [0.0, 0.1, 0.9]],
        hard_blob_index=[0, 1, 2],
        attention_weights=[0.1, 0.3, 0.6],
        blob_residue_indices=[[0], [1], [2]],
    )
    result = compute_attention_rank_correlation(export_a, export_b)
    assert result["spearman_rho"] == pytest.approx(-1.0, abs=1e-6)
    assert result["top1_agree"] == 0.0


def test_attention_rank_correlation_single_blob():
    """Returns NaN for single-blob proteins (rank correlation undefined)."""
    export_a = _make_synthetic_export(
        protein_id="prot_H",
        assignment_matrix=[[1.0], [1.0]],
        hard_blob_index=[0, 0],
        attention_weights=[1.0],
        blob_residue_indices=[[0, 1]],
    )
    export_b = _make_synthetic_export(
        protein_id="prot_H",
        assignment_matrix=[[1.0], [1.0]],
        hard_blob_index=[0, 0],
        attention_weights=[1.0],
        blob_residue_indices=[[0, 1]],
    )
    result = compute_attention_rank_correlation(export_a, export_b)
    assert math.isnan(result["spearman_rho"])
    assert result["num_matched_blobs"] == 1


def test_seed_residue_overlap_identical():
    """Jaccard=1.0 for identical hard blob assignments."""
    export_a, export_b = _make_default_export_pair()
    result = compute_seed_residue_overlap(export_a, export_b)
    assert result["mean_jaccard"] == pytest.approx(1.0, abs=1e-6)


def test_seed_residue_overlap_disjoint():
    """Jaccard=0.0 when matched blobs share no residues."""
    export_a = _make_synthetic_export(
        protein_id="prot_I",
        assignment_matrix=[[0.9, 0.1], [0.1, 0.9]],
        hard_blob_index=[0, 1],
        attention_weights=[0.6, 0.4],
        blob_residue_indices=[[0], [1]],
    )
    # Same soft structure so Hungarian matches 0->0, 1->1,
    # but hard assignments are swapped
    export_b = _make_synthetic_export(
        protein_id="prot_I",
        assignment_matrix=[[0.9, 0.1], [0.1, 0.9]],
        hard_blob_index=[0, 1],
        attention_weights=[0.6, 0.4],
        blob_residue_indices=[[1], [0]],  # swapped residues
    )
    result = compute_seed_residue_overlap(export_a, export_b)
    assert result["mean_jaccard"] == pytest.approx(0.0, abs=1e-6)


def test_blob_geometry_identical_sizes():
    """Size ratio=1.0 for identical blob sizes."""
    export_a, export_b = _make_default_export_pair()
    result = compute_blob_geometry_consistency(export_a, export_b)
    assert result["mean_size_ratio"] == pytest.approx(1.0, abs=1e-6)


def test_compute_all_pairwise_metrics_keys():
    """All expected keys are present in composite output."""
    export_a, export_b = _make_default_export_pair()
    result = compute_all_pairwise_metrics(export_a, export_b)
    expected_keys = {
        "protein_id",
        "pred_agree", "confidence_a", "confidence_b", "confidence_diff",
        "pred_label_a", "pred_label_b", "true_label_index",
        "nmi", "ari", "num_blobs_a", "num_blobs_b",
        "num_valid_residues", "fraction_assigned_both",
        "spearman_rho", "spearman_pvalue", "kendall_tau", "kendall_pvalue",
        "top1_agree", "num_matched_blobs", "attention_mae",
        "mean_jaccard", "min_jaccard", "max_jaccard",
        "size_correlation", "mean_size_ratio",
    }
    assert expected_keys.issubset(set(result.keys())), (
        f"Missing keys: {expected_keys - set(result.keys())}"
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
    # 2 proteins, each present in 3 seeds -> 2 proteins * 3 pairs = 6 rows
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
    # 3 seeds -> C(3,2)=3 pairs * 1 protein = 3 rows
    assert len(df) == 3
    assert "seed_pair" in df.columns


def test_compute_prediction_kappa_perfect():
    """Kappa=1.0 when all seeds predict identically (with multiple classes present)."""
    # Need at least 2 different classes for kappa to be well-defined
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
        protein_exports[e["protein_id"]] = [e, e, e]  # 3 identical seeds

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

        # Create 3 seed export directories with 2 shared proteins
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
        assert summary["num_seed_pairs"] == 3  # C(3,2)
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
    # matching tests
    test_build_soft_assignment_matrix_shape()
    test_build_hard_partition_vector_labels()
    test_build_hard_partition_vector_unassigned()
    test_cost_matrix_identical_assignments()
    test_cost_matrix_disjoint_assignments()
    test_hungarian_match_identical_exports()
    test_hungarian_match_permuted_blobs()
    test_hungarian_match_different_blob_counts()
    test_hungarian_match_rejects_mismatched_residues()

    # metrics tests
    test_prediction_agreement_same_label()
    test_prediction_agreement_different_label()
    test_partition_similarity_identical()
    test_partition_similarity_permuted()
    test_partition_similarity_different()
    test_attention_rank_correlation_identical()
    test_attention_rank_correlation_reversed()
    test_attention_rank_correlation_single_blob()
    test_seed_residue_overlap_identical()
    test_seed_residue_overlap_disjoint()
    test_blob_geometry_identical_sizes()
    test_compute_all_pairwise_metrics_keys()

    # aggregation tests
    test_load_seed_exports_matches_index()
    test_compute_pairwise_robustness_shape()
    test_compute_prediction_kappa_perfect()
    test_aggregate_contains_expected_keys()
    test_write_outputs_creates_files()
    test_run_robustness_analysis_end_to_end()
    test_run_robustness_analysis_two_seeds()

    print("All 28 tests passed.")
