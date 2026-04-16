"""
Pooled VenusX dataset across all site-fragment categories.

Combines multiple VenusX targets (Act, BindI, Evo, Motif, Dom) into a unified
dataset with:
- Pretrain pool: small labeled subset (e.g., 10% of train + 10% of val)
- Main pool: remaining 90% train + 90% val (residue labels ignored during
  main training, simulating semi-supervised setup)
- Test: full pooled test set

Unifies the InterPro label space across categories via a new token map.
"""

from __future__ import annotations

import copy
import json
import random
from pathlib import Path
from typing import Sequence

import torch
from loguru import logger
from omegaconf import OmegaConf

from .venusx_dataset import (
    VENUSX_TARGETS,
    load_prepared_structures,
)


def _build_unified_token_map(
    per_target_structures: dict[str, dict[str, list[dict]]],
) -> tuple[dict[str, int], int]:
    """
    Build a single InterPro → index mapping across all target datasets.

    Uses `interpro_id` strings (not pre-remapped `label` integers).
    Returns (token_map, num_classes).
    """
    all_ids = set()
    for target, splits in per_target_structures.items():
        for split_name, items in splits.items():
            for s in items:
                all_ids.add(str(s["interpro_id"]))

    sorted_ids = sorted(all_ids)
    token_map = {iid: idx for idx, iid in enumerate(sorted_ids)}
    return token_map, len(token_map)


def _remap_labels(
    structures: list[dict], unified_token_map: dict[str, int]
) -> list[dict]:
    """Assign a new `label` field based on the unified token map. Mutates copies."""
    out = []
    for s in structures:
        new_s = dict(s)
        new_s["label"] = unified_token_map[str(s["interpro_id"])]
        out.append(new_s)
    return out


def _subsample(
    items: list[dict], fraction: float, seed: int
) -> tuple[list[dict], list[dict]]:
    """Deterministically split `items` into (subsample, remainder)."""
    rng = random.Random(seed)
    idx = list(range(len(items)))
    rng.shuffle(idx)
    n_sub = max(1, int(round(len(items) * fraction))) if items else 0
    sub_set = set(idx[:n_sub])
    subsample = [items[i] for i in range(len(items)) if i in sub_set]
    remainder = [items[i] for i in range(len(items)) if i not in sub_set]
    return subsample, remainder


def load_pooled_venusx(
    cfg_base,
    targets: Sequence[str] = VENUSX_TARGETS,
    pretrain_fraction: float = 0.1,
    seed: int = 42,
) -> tuple[dict[str, list[dict]], int]:
    """
    Load and pool VenusX categories (RAM-resident version).

    Warning: this keeps the entire pooled dataset in memory. For large targets
    (e.g. Dom with 84k samples), prefer ``stream_pool_to_shards`` which
    processes one target at a time and writes directly to disk.

    Returns:
        (pooled_dict, num_classes)
    """
    per_target_structures: dict[str, dict[str, list[dict]]] = {}

    for target in targets:
        logger.info("Loading VenusX target: {}", target)
        cfg = OmegaConf.create(OmegaConf.to_container(cfg_base, resolve=True))
        cfg.datasets.target = target

        structures, _ = load_prepared_structures(cfg)
        # Tag each structure with its source target for bookkeeping
        for split_name, items in structures.items():
            for s in items:
                s["venusx_target"] = target
        per_target_structures[target] = structures

    # Build unified token map
    token_map, num_classes = _build_unified_token_map(per_target_structures)
    logger.success("Pooled {} InterPro classes across {} targets", num_classes, len(targets))

    pooled: dict[str, list[dict]] = {
        "pretrain_train": [],
        "pretrain_val": [],
        "main_train": [],
        "main_val": [],
        "test": [],
    }

    for target in targets:
        splits = per_target_structures[target]

        # Remap labels into unified space
        train = _remap_labels(splits.get("train", []), token_map)
        val = _remap_labels(splits.get("val", []), token_map)
        test = _remap_labels(splits.get("test", []), token_map)

        # Split train/val into pretrain fraction + remainder
        pre_train, rest_train = _subsample(train, pretrain_fraction, seed + hash(target) % 1000)
        pre_val, rest_val = _subsample(val, pretrain_fraction, seed + hash(target) % 1000 + 1)

        pooled["pretrain_train"].extend(pre_train)
        pooled["pretrain_val"].extend(pre_val)
        pooled["main_train"].extend(rest_train)
        pooled["main_val"].extend(rest_val)
        pooled["test"].extend(test)

        logger.info(
            "  {}: pre_train={}, pre_val={}, main_train={}, main_val={}, test={}",
            target, len(pre_train), len(pre_val), len(rest_train), len(rest_val), len(test),
        )

    logger.success(
        "Pool totals: pretrain_train={}, pretrain_val={}, main_train={}, main_val={}, test={}",
        len(pooled["pretrain_train"]), len(pooled["pretrain_val"]),
        len(pooled["main_train"]), len(pooled["main_val"]), len(pooled["test"]),
    )

    # Attach token map to pooled dict for later save
    pooled["_token_map"] = token_map

    return pooled, num_classes


def _discover_interpro_ids(cfg_base, targets: Sequence[str]) -> dict[str, int]:
    """
    Light pre-pass: load each target once, extract InterPro IDs, free memory.
    Returns the unified token map without holding all structures.
    """
    all_ids: set[str] = set()
    for target in targets:
        logger.info("Scanning InterPro IDs for target: {}", target)
        cfg = OmegaConf.create(OmegaConf.to_container(cfg_base, resolve=True))
        cfg.datasets.target = target
        structures, _ = load_prepared_structures(cfg)
        for items in structures.values():
            for s in items:
                all_ids.add(str(s["interpro_id"]))
        del structures
    token_map = {iid: idx for idx, iid in enumerate(sorted(all_ids))}
    return token_map


def stream_pool_to_shards(
    cfg_base,
    out_dir: str | Path,
    targets: Sequence[str] = VENUSX_TARGETS,
    pretrain_fraction: float = 0.1,
    seed: int = 42,
    shard_size: int = 1000,
) -> tuple[dict[str, dict], dict[str, int]]:
    """
    Load each target one-at-a-time and write split shards directly to disk.
    Never holds more than one target + one current shard in RAM.

    Args:
        cfg_base: Hydra config.
        out_dir: directory to write shard files + manifest.json.
        targets: VenusX targets to pool.
        pretrain_fraction: fraction split into the labeled pretrain pool.
        seed: deterministic split seed.
        shard_size: proteins per on-disk shard.

    Returns:
        (manifest, token_map) — manifest compatible with ShardedStreamingDataset.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Pass 1: build unified token map by scanning InterPro IDs only.
    token_map = _discover_interpro_ids(cfg_base, targets)
    num_classes = len(token_map)
    logger.success(
        "Unified {} InterPro classes across {} targets", num_classes, len(targets)
    )

    split_names = ("pretrain_train", "pretrain_val", "main_train", "main_val", "test")
    split_buffers: dict[str, list[dict]] = {s: [] for s in split_names}
    split_shard_idx: dict[str, int] = {s: 0 for s in split_names}
    split_paths: dict[str, list[str]] = {s: [] for s in split_names}
    split_node_counts: dict[str, list[int]] = {s: [] for s in split_names}
    split_totals: dict[str, int] = {s: 0 for s in split_names}

    for s in split_names:
        (out_dir / s).mkdir(parents=True, exist_ok=True)

    def _flush(split: str, force: bool = False) -> None:
        buf = split_buffers[split]
        while len(buf) >= shard_size:
            chunk = buf[:shard_size]
            buf = buf[shard_size:]
            idx = split_shard_idx[split]
            path = out_dir / split / f"shard_{idx:04d}.pt"
            torch.save(chunk, path)
            split_paths[split].append(str(path))
            split_node_counts[split].extend(len(p["seq"]) for p in chunk)
            split_totals[split] += len(chunk)
            split_shard_idx[split] += 1
        if force and buf:
            idx = split_shard_idx[split]
            path = out_dir / split / f"shard_{idx:04d}.pt"
            torch.save(buf, path)
            split_paths[split].append(str(path))
            split_node_counts[split].extend(len(p["seq"]) for p in buf)
            split_totals[split] += len(buf)
            split_shard_idx[split] += 1
            buf = []
        split_buffers[split] = buf

    # Pass 2: one target at a time, split and append to buffers; flush periodically.
    for target in targets:
        logger.info("Loading + sharding target: {}", target)
        cfg = OmegaConf.create(OmegaConf.to_container(cfg_base, resolve=True))
        cfg.datasets.target = target
        structures, _ = load_prepared_structures(cfg)

        train = _remap_labels(structures.get("train", []), token_map)
        val = _remap_labels(structures.get("val", []), token_map)
        test = _remap_labels(structures.get("test", []), token_map)
        del structures

        pre_train, rest_train = _subsample(train, pretrain_fraction, seed + hash(target) % 1000)
        pre_val, rest_val = _subsample(val, pretrain_fraction, seed + hash(target) % 1000 + 1)
        del train, val

        for s in pre_train:
            s["venusx_target"] = target
            split_buffers["pretrain_train"].append(s)
        _flush("pretrain_train")

        for s in pre_val:
            s["venusx_target"] = target
            split_buffers["pretrain_val"].append(s)
        _flush("pretrain_val")

        for s in rest_train:
            s["venusx_target"] = target
            split_buffers["main_train"].append(s)
        _flush("main_train")

        for s in rest_val:
            s["venusx_target"] = target
            split_buffers["main_val"].append(s)
        _flush("main_val")

        for s in test:
            s["venusx_target"] = target
            split_buffers["test"].append(s)
        _flush("test")

        # Free target references before loading the next
        del pre_train, pre_val, rest_train, rest_val, test
        import gc
        gc.collect()

        logger.info(
            "  After {}: pretrain_train={}, pretrain_val={}, main_train={}, main_val={}, test={}",
            target,
            split_totals["pretrain_train"] + len(split_buffers["pretrain_train"]),
            split_totals["pretrain_val"] + len(split_buffers["pretrain_val"]),
            split_totals["main_train"] + len(split_buffers["main_train"]),
            split_totals["main_val"] + len(split_buffers["main_val"]),
            split_totals["test"] + len(split_buffers["test"]),
        )

    # Flush any remaining partial shards
    for s in split_names:
        _flush(s, force=True)

    manifest: dict[str, dict] = {}
    for s in split_names:
        manifest[s] = {
            "shard_paths": split_paths[s],
            "shard_size": shard_size,
            "total_items": split_totals[s],
            "node_counts": split_node_counts[s],
        }

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))

    logger.success(
        "Stream-sharded splits: pretrain_train={}, pretrain_val={}, main_train={}, main_val={}, test={}",
        split_totals["pretrain_train"], split_totals["pretrain_val"],
        split_totals["main_train"], split_totals["main_val"], split_totals["test"],
    )
    return manifest, token_map


def save_pooled_token_map(token_map: dict[str, int], path: str) -> None:
    """Save the unified token map for later inference."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps({"1": token_map}, indent=2, sort_keys=True))
