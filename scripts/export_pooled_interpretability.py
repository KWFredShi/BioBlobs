"""
Post-hoc interpretability export for the pooled VenusX semi-supervised setup.

Loads data from streaming shards (no full dataset in RAM) and exports per-protein
JSON files compatible with the blob robustness analysis.

Usage:
    python scripts/export_pooled_interpretability.py \
        --config <resolved_config.yaml> \
        --checkpoint <best.ckpt> \
        --shards-manifest <shards/manifest.json> \
        --token-map <pooled_token_map.json> \
        --num-classes <num_classes> \
        --split main_val \
        --output-dir <export_dir>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from omegaconf import OmegaConf
from torch_geometric.loader import DataLoader
from loguru import logger

from bioblobs.analysis.posthoc_blob_interpretability import (
    _ensure_directory,
    _export_loader,
    load_posthoc_model,
    resolve_device,
)
from bioblobs.datasets.featurizers import build_featurizer
from bioblobs.datasets.streaming_dataset import (
    ShardBatchSampler,
    ShardedStreamingDataset,
    load_streaming_manifest,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--shards-manifest", required=True)
    p.add_argument("--token-map", required=True)
    p.add_argument("--num-classes", type=int, required=True)
    p.add_argument("--split", default="main_val")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--top-k-blobs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=64)
    return p.parse_args()


def _label_decoder_from_token_map(token_map_path: str) -> dict[int, str]:
    payload = json.loads(Path(token_map_path).read_text())
    level_map = payload.get("1", {})
    return {int(v): str(k) for k, v in level_map.items()}


def main():
    args = parse_args()
    device = resolve_device(args.device)

    # ── Load model ──────────────────────────────────────────────────────
    logger.info("Loading model from {}", args.checkpoint)
    model, cfg, _ = load_posthoc_model(
        checkpoint_path=args.checkpoint,
        config_path=args.config,
        num_classes=args.num_classes,
        device=args.device,
    )

    # ── Build streaming dataset ─────────────────────────────────────────
    manifest = load_streaming_manifest(args.shards_manifest)
    split_key = args.split
    if split_key == "val":
        split_key = "main_val"
    if split_key not in manifest:
        raise ValueError(f"Manifest has no key {split_key!r}; keys: {list(manifest)}")

    featurizer = build_featurizer(cfg)
    m = manifest[split_key]
    dataset = ShardedStreamingDataset(
        shard_paths=m["shard_paths"],
        shard_size=m["shard_size"],
        total_items=m["total_items"],
        num_classes=args.num_classes,
        featurizer=featurizer,
        cache_size=2,
    )
    sampler = ShardBatchSampler(
        shard_size=m["shard_size"],
        total_items=m["total_items"],
        batch_size=args.batch_size,
        shuffle=False, seed=0,
    )
    loader = DataLoader(dataset, batch_sampler=sampler, num_workers=0)

    logger.info("Loaded {} samples for split={} ({} shards)",
                m["total_items"], split_key, len(m["shard_paths"]))

    label_decoder = _label_decoder_from_token_map(args.token_map)
    output_path = _ensure_directory(Path(args.output_dir))

    def pdb_resolver(protein_id: str) -> Path:
        return Path("/dev/null/venusx_pooled_pdb") / f"{protein_id}.pdb"

    # Use 'val' as the on-disk split name expected by the robustness analysis
    output_split_name = "val"
    summary_split = _export_loader(
        model=model,
        loader=loader,
        split=output_split_name,
        output_dir=output_path,
        checkpoint_path=str(Path(args.checkpoint).resolve()),
        config_path=str(Path(args.config).resolve()),
        label_decoder=label_decoder,
        top_k_blobs=args.top_k_blobs,
        device=device,
        pdb_resolver=pdb_resolver,
    )

    summary = {
        "mode": "pooled_venusx_streaming",
        "checkpoint_path": str(Path(args.checkpoint).resolve()),
        "config_path": str(Path(args.config).resolve()),
        "device": str(device),
        "split": output_split_name,
        "source_split": split_key,
        "splits": {output_split_name: summary_split},
    }
    (output_path / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    logger.success("Exported {} proteins; failures: {}",
                   summary_split.get("exported_count"),
                   summary_split.get("failure_count"))


if __name__ == "__main__":
    main()
