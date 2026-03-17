"""
Post-hoc blob interpretability export for MIL-based BioBlobs models.
"""

from __future__ import annotations

import json
import random
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from torch_geometric.data import Batch

from bioblobs.atom_representation import (
    extract_backbone_coords,
    get_sequence_from_pdb,
    parse_pdb_file,
    validate_backbone_completion,
)
from bioblobs.datasets import create_dataloader, get_dataset
from bioblobs.datasets.featurizers import build_featurizer
from bioblobs.modules.decoders.mil_decoder import rank_blob_importance
from bioblobs.training import BioBlobsLightningModule

from .blob_viewer import render_blob_html, render_interpretability_browser_html


SUPPORTED_INTERPRETABILITY_SPLITS = ("train", "val")


def load_composed_config(config_path: str):
    """Compose a Hydra config from a config file path."""
    config_file = Path(config_path).resolve()
    if not config_file.exists():
        raise FileNotFoundError(f"Config file not found: {config_file}")

    config_dir = config_file.parent
    config_name = config_file.stem
    with initialize_config_dir(config_dir=str(config_dir), version_base="1.1"):
        cfg = compose(config_name=config_name)

    OmegaConf.set_struct(cfg, False)
    return cfg


def resolve_device(device: str = "auto") -> torch.device:
    """Resolve a requested device string to a torch.device."""
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def validate_ec_interpretability_config(cfg) -> Path:
    """Validate that post-hoc interpretability runs only on EC ProteinShake."""
    datasets_cfg = cfg.get("datasets", {})
    tasks_cfg = cfg.get("tasks", {})

    dataset_name = datasets_cfg.get("dataset_name", "")
    if dataset_name != "ec":
        raise ValueError(
            "Post-hoc interpretability currently supports only the ec_proteinshake dataset."
        )

    problem_type = tasks_cfg.get("problem_type", "multi_class")
    if problem_type != "multi_class":
        raise ValueError(
            "Post-hoc interpretability currently supports only EC multi-class models."
        )

    data_dir = datasets_cfg.get("data_dir")
    if data_dir is None:
        raise ValueError(
            "Post-hoc interpretability requires cfg.datasets.data_dir for ec_proteinshake."
        )

    return Path(data_dir) / "ec_proteinshake"


def _validate_requested_splits(splits: Sequence[str]) -> list[str]:
    normalized = []
    for split in splits:
        if split not in SUPPORTED_INTERPRETABILITY_SPLITS:
            raise ValueError(
                f"Unsupported split {split!r}; expected only {SUPPORTED_INTERPRETABILITY_SPLITS}"
            )
        if split not in normalized:
            normalized.append(split)
    return normalized


def load_posthoc_model(
    checkpoint_path: str,
    config_path: str,
    num_classes: int,
    device: str = "auto",
):
    """
    Load a checkpointed MIL model with interpretability enabled.

    Returns:
        tuple: (lightning_module, cfg, device)
    """
    cfg = load_composed_config(config_path)
    cfg.partitioners.emit_interpretability = True
    cfg.decoders.return_attention = True

    device_obj = resolve_device(device)
    lightning_module = BioBlobsLightningModule(cfg, num_classes)

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )
    state_dict = checkpoint.get("state_dict", checkpoint)
    lightning_module.load_state_dict(state_dict)
    lightning_module.to(device_obj)
    lightning_module.eval()

    return lightning_module, cfg, device_obj


def infer_num_classes_from_checkpoint(checkpoint_path: str) -> int:
    """Infer the decoder output dimension directly from a Lightning checkpoint."""
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )
    state_dict = checkpoint.get("state_dict", checkpoint)
    classifier_key = "model.decoder.mil_head.classifier.1.weight"
    if classifier_key not in state_dict:
        raise KeyError(
            f"Could not infer num_classes from checkpoint; missing key {classifier_key!r}"
        )
    return int(state_dict[classifier_key].shape[0])


def load_label_decoder(cfg) -> Dict[int, str]:
    """Load an integer label -> text label decoder when available."""
    dataset_root = validate_ec_interpretability_config(cfg)

    token_map_path = (
        dataset_root
        / "token_maps.json"
    )
    if not token_map_path.exists():
        return {}

    with open(token_map_path, "r") as handle:
        token_maps = json.load(handle)

    ec_level = "1"
    level_map = token_maps.get(ec_level, {})
    return {int(value): str(key) for key, value in level_map.items()}


def decode_label(label_index: Optional[int], label_decoder: Dict[int, str]) -> Optional[str]:
    """Decode an integer label into a task-specific label string."""
    if label_index is None:
        return None
    return label_decoder.get(int(label_index), str(int(label_index)))


def infer_dataset_pdb_path(cfg, protein_id: str) -> Path:
    """Infer the local PDB path for a dataset protein."""
    dataset_root = validate_ec_interpretability_config(cfg) / "pdb"
    return dataset_root / f"{protein_id}.pdb"


def _ensure_directory(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def _to_serializable(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, dict):
        return {key: _to_serializable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_serializable(item) for item in value]
    return value


def _write_json(data: Dict[str, Any], path: Path) -> None:
    _ensure_directory(path.parent)
    with open(path, "w") as handle:
        json.dump(_to_serializable(data), handle, indent=2)


def _normalize_batch_names(batch) -> List[str]:
    names = getattr(batch, "name", [])
    if isinstance(names, list):
        return [str(name) for name in names]
    return [str(names)]


def _normalize_batch_resnums(batch) -> List[List[int]]:
    resnum = getattr(batch, "resnum", [])
    if isinstance(resnum, list):
        return [list(item) for item in resnum]
    if hasattr(resnum, "tolist"):
        return [list(resnum.tolist())]
    return [list(resnum)]


def _validate_global_mapping_invariants(
    graph_index: int,
    num_clusters_per_graph: torch.Tensor,
    cluster_feature_offsets: torch.Tensor,
    assignment_matrix: torch.Tensor,
) -> int:
    k_g = int(num_clusters_per_graph[graph_index].item())
    if assignment_matrix.shape[1] != k_g:
        raise ValueError(
            f"Graph {graph_index}: assignment matrix columns "
            f"{assignment_matrix.shape[1]} != num_clusters_per_graph {k_g}"
        )

    cluster_span = int(
        cluster_feature_offsets[graph_index + 1].item()
        - cluster_feature_offsets[graph_index].item()
    )
    if cluster_span != k_g:
        raise ValueError(
            f"Graph {graph_index}: cluster_feature_offsets span "
            f"{cluster_span} != num_clusters_per_graph {k_g}"
        )

    return k_g


def build_protein_export(
    *,
    protein_id: str,
    input_mode: str,
    split: str,
    pdb_path: str,
    residue_numbers: Sequence[int],
    valid_node_local_indices: torch.Tensor,
    assignment_matrix: torch.Tensor,
    assignment_type: str,
    attention_weights: torch.Tensor,
    cluster_mask: torch.Tensor,
    instance_logits: torch.Tensor,
    instance_probabilities: torch.Tensor,
    bag_logits: torch.Tensor,
    bag_probabilities: torch.Tensor,
    pred_label_index: int,
    true_label_index: Optional[int],
    label_decoder: Dict[int, str],
    checkpoint_path: str,
    config_path: str,
    cluster_presence: Optional[torch.Tensor] = None,
    presence_threshold: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Build the exported JSON payload for a single protein.
    """
    valid_node_local_indices = valid_node_local_indices.detach().cpu().long()
    assignment_matrix = assignment_matrix.detach().cpu()
    attention_weights = attention_weights.detach().cpu()
    cluster_mask = cluster_mask.detach().cpu()
    if cluster_presence is not None:
        cluster_presence = cluster_presence.detach().cpu()
    instance_logits = instance_logits.detach().cpu()
    instance_probabilities = instance_probabilities.detach().cpu()
    bag_logits = bag_logits.detach().cpu()
    bag_probabilities = bag_probabilities.detach().cpu()

    if assignment_type not in {"soft", "hard"}:
        raise ValueError(f"Unsupported assignment_type: {assignment_type}")
    if valid_node_local_indices.numel() != assignment_matrix.shape[0]:
        raise ValueError(
            f"{protein_id}: valid_node_local_indices rows "
            f"{valid_node_local_indices.numel()} != assignment rows {assignment_matrix.shape[0]}"
        )

    if cluster_mask.numel() != assignment_matrix.shape[1]:
        raise ValueError(
            f"{protein_id}: cluster mask width {cluster_mask.numel()} != "
            f"assignment columns {assignment_matrix.shape[1]}"
        )
    if cluster_presence is not None and cluster_presence.numel() != assignment_matrix.shape[1]:
        raise ValueError(
            f"{protein_id}: cluster presence width {cluster_presence.numel()} != "
            f"assignment columns {assignment_matrix.shape[1]}"
        )

    active_blob_mask = cluster_mask.bool()
    if cluster_presence is not None and presence_threshold is not None:
        active_blob_mask = active_blob_mask & (cluster_presence >= float(presence_threshold))
    active_blob_indices = active_blob_mask.nonzero(as_tuple=True)[0]
    active_blob_count = int(active_blob_indices.numel())

    ranked_values, ranked_indices = rank_blob_importance(
        attention_weights.unsqueeze(0),
        active_blob_mask.unsqueeze(0),
        top_k=None,
    )
    ranked_indices = ranked_indices[0]
    ranked_values = ranked_values[0]
    ranked_indices = ranked_indices[ranked_indices >= 0]
    ranked_values = ranked_values[: ranked_indices.numel()]

    rank_map = {
        int(blob_idx): rank + 1 for rank, blob_idx in enumerate(ranked_indices.tolist())
    }
    if len(rank_map) != active_blob_count:
        raise ValueError(f"{protein_id}: blob ranks are not unique")

    if assignment_matrix.shape[0] > 0 and active_blob_count > 0:
        weighted_assignments = assignment_matrix[:, active_blob_indices]
        weighted_assignments = weighted_assignments * attention_weights[
            active_blob_indices
        ].unsqueeze(0)
        best_local_idx = weighted_assignments.argmax(dim=-1)
        best_scores = weighted_assignments.gather(
            1, best_local_idx.unsqueeze(-1)
        ).squeeze(-1)
        hard_blob_index_per_valid_residue = active_blob_indices[best_local_idx]
        hard_blob_index_per_valid_residue = torch.where(
            best_scores > 0,
            hard_blob_index_per_valid_residue,
            torch.full_like(hard_blob_index_per_valid_residue, -1),
        )
    else:
        hard_blob_index_per_valid_residue = torch.full(
            (assignment_matrix.shape[0],), -1, dtype=torch.long
        )

    valid_residue_mask = [False] * len(residue_numbers)
    for residue_index in valid_node_local_indices.tolist():
        if 0 <= residue_index < len(valid_residue_mask):
            valid_residue_mask[residue_index] = True

    blob_records = []
    for blob_index in active_blob_indices.tolist():
        if blob_index not in rank_map:
            raise ValueError(f"{protein_id}: blob_index {blob_index} missing rank")

        residue_selector = hard_blob_index_per_valid_residue == blob_index
        residue_indices = valid_node_local_indices[residue_selector].tolist()
        residue_nums = [residue_numbers[idx] for idx in residue_indices]

        blob_records.append(
            {
                "blob_index": int(blob_index),
                "attention": float(attention_weights[blob_index].item()),
                "rank": int(rank_map[blob_index]),
                "size": int(len(residue_indices)),
                "instance_logits": instance_logits[blob_index].tolist(),
                "instance_probabilities": instance_probabilities[blob_index].tolist(),
                "residue_indices": residue_indices,
                "residue_numbers": residue_nums,
            }
        )

    if len(blob_records) != active_blob_count:
        raise ValueError(
            f"{protein_id}: blob record count {len(blob_records)} != active blob count {active_blob_count}"
        )

    sorted_ranks = sorted(blob["rank"] for blob in blob_records)
    expected_ranks = list(range(1, active_blob_count + 1))
    if sorted_ranks != expected_ranks:
        raise ValueError(f"{protein_id}: blob ranks are not a contiguous 1..K sequence")

    export = {
        "schema_version": 1,
        "protein_id": protein_id,
        "input_mode": input_mode,
        "split": split,
        "checkpoint_path": checkpoint_path,
        "config_path": config_path,
        "pdb_path": pdb_path,
        "assignment_type": assignment_type,
        "ranked_blob_indices": ranked_indices.tolist(),
        "active_blob_indices": active_blob_indices.tolist(),
        "prediction": {
            "pred_label_index": int(pred_label_index),
            "pred_label_text": decode_label(pred_label_index, label_decoder),
            "true_label_index": (
                int(true_label_index) if true_label_index is not None else None
            ),
            "true_label_text": decode_label(true_label_index, label_decoder),
            "bag_logits": bag_logits.tolist(),
            "bag_probabilities": bag_probabilities.tolist(),
            "confidence": float(bag_probabilities.max().item()),
        },
        "residues": {
            "residue_numbers": list(residue_numbers),
            "valid_residue_mask": valid_residue_mask,
            "valid_residue_indices": valid_node_local_indices.tolist(),
        },
        "soft_assignments": (
            assignment_matrix.tolist() if assignment_type == "soft" else None
        ),
        "cluster_presence": (
            cluster_presence.tolist() if cluster_presence is not None else None
        ),
        "presence_threshold": presence_threshold,
        "assignment_matrix": assignment_matrix.tolist(),
        "hard_blob_index_per_valid_residue": hard_blob_index_per_valid_residue.tolist(),
        "blobs": blob_records,
        "top_blob_attention": (
            float(ranked_values[0].item()) if ranked_values.numel() > 0 else 0.0
        ),
    }
    return export


def _build_index_row(export: Dict[str, Any], json_path: Path, html_path: Optional[Path]) -> Dict[str, Any]:
    prediction = export["prediction"]
    return {
        "protein_id": export["protein_id"],
        "split": export["split"],
        "json_path": str(json_path),
        "html_path": str(html_path) if html_path is not None else "",
        "pred_label_index": prediction["pred_label_index"],
        "pred_label_text": prediction["pred_label_text"],
        "true_label_index": prediction["true_label_index"],
        "true_label_text": prediction["true_label_text"],
        "confidence": prediction["confidence"],
        "num_blobs": len(export["blobs"]),
        "top_blob_attention": export["top_blob_attention"],
    }


def _sample_browser_rows(
    rows: Sequence[Dict[str, Any]],
    *,
    split: str,
    sample_size: int,
    sample_seed: int,
) -> list[Dict[str, Any]]:
    if sample_size <= 0:
        raise ValueError("browser_sample_size must be positive")

    sorted_rows = sorted(rows, key=lambda row: str(row["protein_id"]))
    if len(sorted_rows) <= sample_size:
        return sorted_rows

    rng = random.Random(f"{sample_seed}:{split}")
    sampled = rng.sample(sorted_rows, sample_size)
    return sorted(sampled, key=lambda row: str(row["protein_id"]))


def _build_browser_label(text: Optional[str], index: Optional[int]) -> Dict[str, Any]:
    return {
        "text": text,
        "index": index,
    }


def _build_browser_manifest_entry(
    export: Dict[str, Any],
    *,
    pdb_url: str,
) -> Dict[str, Any]:
    prediction = export["prediction"]
    blobs = sorted(export["blobs"], key=lambda blob: blob["rank"])
    return {
        "protein_id": export["protein_id"],
        "split": export["split"],
        "confidence": prediction["confidence"],
        "pdb_url": pdb_url,
        "true_label": _build_browser_label(
            prediction["true_label_text"],
            prediction["true_label_index"],
        ),
        "predicted_label": _build_browser_label(
            prediction["pred_label_text"],
            prediction["pred_label_index"],
        ),
        "blobs": [
            {
                "rank": blob["rank"],
                "blob_index": blob["blob_index"],
                "attention": blob["attention"],
                "size": blob["size"],
                "residue_numbers": blob["residue_numbers"],
            }
            for blob in blobs
        ],
    }


def build_interpretability_browser_bundle(
    output_dir: str,
    *,
    splits: Sequence[str],
    sample_size: int = 100,
    sample_seed: int = 0,
    default_top_k_blobs: int = 5,
) -> Dict[str, Any]:
    """Build the static browser bundle from exported per-protein artifacts."""
    requested_splits = _validate_requested_splits(splits)
    output_path = Path(output_dir)
    browser_dir = _ensure_directory(output_path / "browser")
    pdb_assets_root = _ensure_directory(browser_dir / "assets" / "pdb")

    manifest = {
        "schema_version": 1,
        "dataset_name": "ec",
        "sample_size_per_split": int(sample_size),
        "sample_seed": int(sample_seed),
        "default_top_k_blobs": int(default_top_k_blobs),
        "splits": {split: [] for split in SUPPORTED_INTERPRETABILITY_SPLITS},
    }
    sampled_counts = {split: 0 for split in SUPPORTED_INTERPRETABILITY_SPLITS}

    for split in SUPPORTED_INTERPRETABILITY_SPLITS:
        if split not in requested_splits:
            continue

        index_path = output_path / split / "index.csv"
        if not index_path.exists():
            raise FileNotFoundError(
                f"Cannot build browser bundle; missing split index {index_path}"
            )

        rows_df = pd.read_csv(index_path)
        rows = rows_df.to_dict(orient="records")
        sampled_rows = _sample_browser_rows(
            rows,
            split=split,
            sample_size=sample_size,
            sample_seed=sample_seed,
        )

        split_asset_dir = _ensure_directory(pdb_assets_root / split)
        entries = []
        for row in sampled_rows:
            json_path = Path(row["json_path"])
            with open(json_path, "r") as handle:
                export = json.load(handle)

            src_pdb_path = Path(export["pdb_path"])
            if not src_pdb_path.exists():
                raise FileNotFoundError(
                    f"Cannot build browser bundle; missing PDB asset {src_pdb_path}"
                )

            dst_pdb_path = split_asset_dir / f"{export['protein_id']}.pdb"
            shutil.copy2(src_pdb_path, dst_pdb_path)
            pdb_url = dst_pdb_path.relative_to(browser_dir).as_posix()
            entries.append(
                _build_browser_manifest_entry(
                    export,
                    pdb_url=pdb_url,
                )
            )

        manifest["splits"][split] = entries
        sampled_counts[split] = len(entries)

    manifest_path = browser_dir / "manifest.json"
    _write_json(manifest, manifest_path)

    index_html = render_interpretability_browser_html(
        manifest_url="./manifest.json",
        default_top_k_blobs=default_top_k_blobs,
    )
    index_path = browser_dir / "index.html"
    index_path.write_text(index_html)

    return {
        "browser_dir": str(browser_dir.resolve()),
        "index_html": str(index_path.resolve()),
        "manifest_path": str(manifest_path.resolve()),
        "sampled_counts": sampled_counts,
        "local_server_command": (
            f"python -m http.server 8000 --directory {str(browser_dir.resolve())}"
        ),
    }


def _run_posthoc_inference(
    model: BioBlobsLightningModule,
    batch,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
    batch = batch.to(device)
    with torch.no_grad():
        logits, extra = model(batch)
        probabilities = torch.softmax(logits, dim=-1)
    return logits.detach().cpu(), probabilities.detach().cpu(), extra


def _export_loader(
    model: BioBlobsLightningModule,
    loader,
    split: str,
    output_dir: Path,
    checkpoint_path: str,
    config_path: str,
    label_decoder: Dict[int, str],
    top_k_blobs: Optional[int],
    device: torch.device,
    pdb_resolver,
) -> Dict[str, Any]:
    split_dir = _ensure_directory(output_dir / split)
    proteins_dir = _ensure_directory(split_dir / "proteins")
    figures_dir = _ensure_directory(split_dir / "figures")

    index_rows = []
    failures = []
    exported_count = 0

    for batch_idx, batch in enumerate(loader):
        logits, probabilities, extra = _run_posthoc_inference(model, batch, device)
        if "attention_weights" not in extra or "partitioner_info" not in extra:
            raise ValueError(
                "Post-hoc interpretability requires MIL attention and partitioner interpretability payloads"
            )

        attention_weights = extra["attention_weights"].detach().cpu()
        cluster_mask = extra["cluster_mask"].detach().cpu()
        instance_logits = extra["instance_logits"].detach().cpu()
        instance_probabilities = extra["instance_probabilities"].detach().cpu()
        partitioner_info = extra["partitioner_info"]
        assignment_type = partitioner_info["assignment_type"]
        num_clusters_per_graph = partitioner_info["num_clusters_per_graph"].detach().cpu()
        cluster_feature_offsets = partitioner_info["cluster_feature_offsets"].detach().cpu()
        valid_node_indices = partitioner_info["valid_node_local_indices_per_graph"]
        assignment_matrices = partitioner_info["assignment_matrices_per_graph"]
        cluster_presence_per_graph = partitioner_info.get("cluster_presence_per_graph")
        presence_threshold = partitioner_info.get("presence_threshold")

        protein_names = _normalize_batch_names(batch)
        resnum_lists = _normalize_batch_resnums(batch)
        true_labels = batch.y.detach().cpu().tolist()

        for protein_idx, protein_id in enumerate(protein_names):
            try:
                k_g = _validate_global_mapping_invariants(
                    protein_idx,
                    num_clusters_per_graph,
                    cluster_feature_offsets,
                    assignment_matrices[protein_idx],
                )
                export = build_protein_export(
                    protein_id=protein_id,
                    input_mode="dataset",
                    split=split,
                    pdb_path=str(pdb_resolver(protein_id)),
                    residue_numbers=resnum_lists[protein_idx],
                    valid_node_local_indices=valid_node_indices[protein_idx],
                    assignment_matrix=assignment_matrices[protein_idx],
                    assignment_type=assignment_type,
                    attention_weights=attention_weights[protein_idx, :k_g],
                    cluster_mask=cluster_mask[protein_idx, :k_g],
                    cluster_presence=(
                        cluster_presence_per_graph[protein_idx]
                        if cluster_presence_per_graph is not None
                        else None
                    ),
                    presence_threshold=presence_threshold,
                    instance_logits=instance_logits[protein_idx, :k_g],
                    instance_probabilities=instance_probabilities[protein_idx, :k_g],
                    bag_logits=logits[protein_idx],
                    bag_probabilities=probabilities[protein_idx],
                    pred_label_index=int(torch.argmax(probabilities[protein_idx]).item()),
                    true_label_index=int(true_labels[protein_idx]),
                    label_decoder=label_decoder,
                    checkpoint_path=checkpoint_path,
                    config_path=config_path,
                )
                json_path = proteins_dir / f"{protein_id}.json"
                _write_json(export, json_path)

                html_path = figures_dir / f"{protein_id}.html"
                try:
                    render_blob_html(
                        str(json_path),
                        output_html=str(html_path),
                        top_k_blobs=top_k_blobs,
                        show_prediction_panel=True,
                        show_blob_scores=True,
                    )
                except Exception as exc:  # pragma: no cover - handled in index only
                    html_path = None
                    failures.append(
                        {
                            "protein_id": protein_id,
                            "batch_idx": batch_idx,
                            "error": f"HTML render failed: {exc}",
                        }
                    )

                index_rows.append(_build_index_row(export, json_path, html_path))
                exported_count += 1
            except Exception as exc:
                failures.append(
                    {
                        "protein_id": protein_id,
                        "batch_idx": batch_idx,
                        "error": str(exc),
                    }
                )

    index_path = split_dir / "index.csv"
    pd.DataFrame(index_rows).to_csv(index_path, index=False)
    return {
        "split": split,
        "index_path": str(index_path),
        "exported_count": exported_count,
        "failure_count": len(failures),
        "failures": failures,
    }


def export_dataset_interpretability(
    checkpoint_path: str,
    config_path: str,
    splits: Sequence[str],
    output_dir: str,
    device: str = "auto",
    browser_sample_size: int = 100,
    browser_sample_seed: int = 0,
    top_k_blobs: Optional[int] = 5,
) -> Dict[str, Any]:
    """Export post-hoc interpretability artifacts for EC ProteinShake splits."""
    cfg = load_composed_config(config_path)
    validate_ec_interpretability_config(cfg)
    splits = _validate_requested_splits(splits)
    train_dataset, val_dataset, test_dataset, num_classes = get_dataset(cfg)
    model, cfg, device_obj = load_posthoc_model(
        checkpoint_path=checkpoint_path,
        config_path=config_path,
        num_classes=num_classes,
        device=device,
    )

    datasets = {
        "train": train_dataset,
        "val": val_dataset,
        "test": test_dataset,
    }
    label_decoder = load_label_decoder(cfg)
    output_path = _ensure_directory(Path(output_dir))

    summary = {
        "mode": "dataset",
        "dataset_name": "ec",
        "checkpoint_path": str(Path(checkpoint_path).resolve()),
        "config_path": str(Path(config_path).resolve()),
        "device": str(device_obj),
        "top_k_blobs": top_k_blobs,
        "browser_sample_size": int(browser_sample_size),
        "browser_sample_seed": int(browser_sample_seed),
        "splits": {},
    }

    for split in splits:
        if split not in datasets:
            raise ValueError(f"Unknown split {split!r}; expected one of {sorted(datasets)}")
        loader = create_dataloader(
            datasets[split],
            cfg.training.batch_size,
            cfg.training.num_workers,
            shuffle=False,
        )
        summary["splits"][split] = _export_loader(
            model=model,
            loader=loader,
            split=split,
            output_dir=output_path,
            checkpoint_path=str(Path(checkpoint_path).resolve()),
            config_path=str(Path(config_path).resolve()),
            label_decoder=label_decoder,
            top_k_blobs=top_k_blobs,
            device=device_obj,
            pdb_resolver=lambda protein_id: infer_dataset_pdb_path(cfg, protein_id),
        )

    summary["browser"] = build_interpretability_browser_bundle(
        str(output_path),
        splits=splits,
        sample_size=browser_sample_size,
        sample_seed=browser_sample_seed,
        default_top_k_blobs=int(top_k_blobs or 5),
    )
    _write_json(summary, output_path / "summary.json")
    return summary


def build_single_protein_batch(
    config_path: str,
    pdb_path: str,
    protein_id: Optional[str] = None,
    true_label: Optional[int] = None,
):
    """Build a one-protein PyG batch from a local PDB file."""
    cfg = load_composed_config(config_path)
    featurizer = build_featurizer(cfg)

    pdb_file = Path(pdb_path).resolve()
    if not pdb_file.exists():
        raise FileNotFoundError(f"PDB file not found: {pdb_file}")

    df = parse_pdb_file(str(pdb_file))
    sequence = get_sequence_from_pdb(df)
    coords, resnums, adjusted_seq = extract_backbone_coords(df, sequence)

    min_completion = cfg.datasets.preprocessing.get("min_backbone_completion", 0.95)
    is_valid, completion_rate = validate_backbone_completion(coords, min_completion)
    if not is_valid:
        raise ValueError(
            f"Protein backbone completion {completion_rate:.2%} below threshold {min_completion:.2%}"
        )

    structure = {
        "name": protein_id or pdb_file.stem.lower(),
        "seq": adjusted_seq,
        "coords": coords,
        "resnum": resnums,
        "label": int(true_label) if true_label is not None else 0,
    }
    data = featurizer.featurize(structure)
    batch = Batch.from_data_list([data])
    return cfg, batch, structure


def export_single_protein_interpretability(
    checkpoint_path: str,
    config_path: str,
    pdb_path: str,
    output_dir: str,
    protein_id: Optional[str] = None,
    true_label: Optional[int] = None,
    device: str = "auto",
    top_k_blobs: Optional[int] = 5,
) -> Dict[str, Any]:
    """Single-protein exports are intentionally unsupported in the EC browser flow."""
    raise ValueError(
        "Single-protein interpretability is disabled for this iteration. "
        "Use export_dataset_interpretability() on the ec_proteinshake dataset instead."
    )
