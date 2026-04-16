"""
Sharded streaming protein dataset.

Stores protein dicts in on-disk shards (each shard = N proteins in one file).
A small LRU cache holds only the currently-needed shard(s), so memory is
bounded by `cache_size * shard_size` per worker regardless of dataset size.

Designed for SGD workflows: load one batch at a time from disk.
Use a contiguous batch sampler (or a shard-aware shuffler) to maximize
cache hits — reading batches in order keeps each shard needed for ~shard_size/batch_size
consecutive steps.
"""

from __future__ import annotations

import json
import random
from collections import OrderedDict
from pathlib import Path
from typing import Sequence

import torch
import torch.utils.data as data


# ──────────────────────────────────────────────────────────────────────────
# Saving: shard a list of protein dicts to disk
# ──────────────────────────────────────────────────────────────────────────


def save_pooled_to_shards(
    pooled: dict[str, list[dict]],
    out_dir: str | Path,
    shard_size: int = 1000,
) -> dict[str, dict]:
    """
    Split each split's protein list into shards of size `shard_size` and write
    each shard to its own `.pt` file. Returns a manifest describing the shards.

    Args:
        pooled: {split_name: [protein_dict, ...]}
        out_dir: directory to write shard files
        shard_size: number of proteins per shard

    Returns:
        manifest: {split_name: {"shard_paths": [...], "shard_size", "total_items", "node_counts"}}
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, dict] = {}

    for split_name, items in pooled.items():
        if split_name.startswith("_"):
            continue
        split_dir = out_dir / split_name
        split_dir.mkdir(parents=True, exist_ok=True)

        shard_paths: list[str] = []
        node_counts: list[int] = []
        for shard_idx, start in enumerate(range(0, len(items), shard_size)):
            shard = items[start:start + shard_size]
            path = split_dir / f"shard_{shard_idx:04d}.pt"
            torch.save(shard, path)
            shard_paths.append(str(path))
            node_counts.extend(len(p["seq"]) for p in shard)

        manifest[split_name] = {
            "shard_paths": shard_paths,
            "shard_size": shard_size,
            "total_items": len(items),
            "node_counts": node_counts,
        }

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    return manifest


def load_streaming_manifest(manifest_path: str | Path) -> dict[str, dict]:
    with open(manifest_path) as f:
        return json.load(f)


# ──────────────────────────────────────────────────────────────────────────
# Map-style shard-backed dataset with LRU shard cache
# ──────────────────────────────────────────────────────────────────────────


class ShardedStreamingDataset(data.Dataset):
    """
    Map-style dataset backed by on-disk shards.

    Memory per worker = cache_size * shard_size * avg_protein_size.
    For shard_size=1000 and cache_size=2, that's a couple GB per worker.

    Works best with contiguous (or near-contiguous) batch access patterns so
    the LRU cache hits. For randomly shuffled access, either:
        - set shard_size=batch_size (1 shard == 1 batch), or
        - use a ShardBatchSampler (see make_shard_batch_sampler below).
    """

    def __init__(
        self,
        shard_paths: Sequence[str | Path],
        shard_size: int,
        total_items: int,
        *,
        num_classes: int,
        featurizer,
        cache_size: int = 2,
        node_counts: Sequence[int] | None = None,
    ):
        if featurizer is None:
            raise ValueError("featurizer cannot be None")
        self.shard_paths = [str(p) for p in shard_paths]
        self.shard_size = shard_size
        self.total_items = total_items
        self.num_classes = num_classes
        self.featurizer = featurizer
        self.cache_size = max(1, int(cache_size))
        self.node_counts = list(node_counts) if node_counts is not None else None
        self._cache: "OrderedDict[int, list[dict]]" = OrderedDict()

    def __len__(self) -> int:
        return self.total_items

    def _get_shard(self, shard_idx: int) -> list[dict]:
        if shard_idx in self._cache:
            self._cache.move_to_end(shard_idx)
            return self._cache[shard_idx]
        shard = torch.load(self.shard_paths[shard_idx], weights_only=False)
        self._cache[shard_idx] = shard
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return shard

    def __getitem__(self, index: int):
        shard_idx = index // self.shard_size
        local_idx = index % self.shard_size
        shard = self._get_shard(shard_idx)
        return self.featurizer.featurize(shard[local_idx])


# ──────────────────────────────────────────────────────────────────────────
# Shard-aware batch sampler
# ──────────────────────────────────────────────────────────────────────────


class ShardBatchSampler(data.Sampler):
    """
    Sample batches that respect shard boundaries: each batch pulls only from
    a single currently-loaded shard. Shuffles shard order per epoch and
    shuffles indices within each shard, so SGD still sees randomized batches
    while the LRU cache hits on every read.

    Yields batches of length `batch_size` (last batch may be smaller unless
    `drop_last=True`).
    """

    def __init__(
        self,
        shard_size: int,
        total_items: int,
        batch_size: int,
        *,
        shuffle: bool = True,
        drop_last: bool = False,
        seed: int = 0,
    ):
        self.shard_size = shard_size
        self.total_items = total_items
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.seed = seed
        self._epoch = 0

        # Build per-shard index ranges
        self._shard_ranges: list[range] = []
        start = 0
        while start < total_items:
            end = min(start + shard_size, total_items)
            self._shard_ranges.append(range(start, end))
            start = end

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def __iter__(self):
        rng = random.Random(self.seed + self._epoch if self.shuffle else 0)
        shard_order = list(range(len(self._shard_ranges)))
        if self.shuffle:
            rng.shuffle(shard_order)

        for shard_idx in shard_order:
            indices = list(self._shard_ranges[shard_idx])
            if self.shuffle:
                rng.shuffle(indices)

            for start in range(0, len(indices), self.batch_size):
                batch = indices[start:start + self.batch_size]
                if self.drop_last and len(batch) < self.batch_size:
                    continue
                yield batch

    def __len__(self) -> int:
        if self.drop_last:
            return sum(
                len(r) // self.batch_size for r in self._shard_ranges
            )
        return sum(
            (len(r) + self.batch_size - 1) // self.batch_size
            for r in self._shard_ranges
        )
