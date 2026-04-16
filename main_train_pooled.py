"""
Phase 2 of semi-supervised consistency experiment:
main training on the 90% pooled VenusX subset using only CE.

Loads the pre-computed pooled splits saved by pretrain_joint.py and
optionally initializes from a pretrained checkpoint.

Usage:
    python main_train_pooled.py \
        --pooled-splits ./pretrained/pooled_splits.pt \
        --pretrain-ckpt ./pretrained/joint_pooled.pt \
        --num-classes <unified_num_classes> \
        --seed 0 \
        --epochs 80 \
        --output-dir ./outputs/main/pretrain/seed_0
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import pytorch_lightning as pl
from omegaconf import OmegaConf
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
from torch_geometric.loader import DataLoader
from loguru import logger

from bioblobs.datasets.featurizers import build_featurizer
from bioblobs.datasets.streaming_dataset import (
    ShardBatchSampler,
    ShardedStreamingDataset,
    load_streaming_manifest,
)
from bioblobs.training import BioBlobsLightningModule
from bioblobs.utils import set_seed


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards-manifest", required=True,
                        help="Path to manifest.json written by pretrain_joint.py")
    parser.add_argument("--pretrain-ckpt", default=None)
    parser.add_argument("--num-classes", type=int, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--config-template", default="conf/pretrain_joint.yaml",
                        help="Hydra config to copy training/encoder/partitioner/decoder settings from")
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Load template config and patch it ──────────────────────────────
    cfg = OmegaConf.load(args.config_template)
    # Resolve any ${...} interpolations to concrete values before mutation
    OmegaConf.resolve(cfg)
    cfg.training.seed = args.seed
    cfg.training.epochs = args.epochs
    cfg.training.batch_size = args.batch_size
    cfg.training.lr = args.lr
    cfg.training.use_cosine_schedule = True
    cfg.training.warmup_epochs = 5
    if args.pretrain_ckpt:
        cfg.partitioners.pretrain_checkpoint = args.pretrain_ckpt
    else:
        cfg.partitioners.pretrain_checkpoint = None

    # Save the resolved config alongside checkpoints (needed by interpretability export)
    OmegaConf.save(cfg, output_dir / "resolved_config.yaml")

    # ── Load streaming shards manifest ──────────────────────────────────
    manifest = load_streaming_manifest(args.shards_manifest)
    logger.info("Streaming manifest loaded:")
    for k in ("main_train", "main_val", "test"):
        logger.info("  {}: {} samples ({} shards)",
                    k, manifest[k]["total_items"], len(manifest[k]["shard_paths"]))

    # ── Build streaming datasets ────────────────────────────────────────
    featurizer = build_featurizer(cfg)

    def _make_ds(split):
        m = manifest[split]
        return ShardedStreamingDataset(
            shard_paths=m["shard_paths"],
            shard_size=m["shard_size"],
            total_items=m["total_items"],
            num_classes=args.num_classes,
            featurizer=featurizer,
            cache_size=2,
            node_counts=m["node_counts"],
        )

    def _make_sampler(split, shuffle):
        m = manifest[split]
        return ShardBatchSampler(
            shard_size=m["shard_size"],
            total_items=m["total_items"],
            batch_size=args.batch_size,
            shuffle=shuffle,
            seed=args.seed if shuffle else 0,
        )

    train_ds = _make_ds("main_train")
    val_ds = _make_ds("main_val")
    test_ds = _make_ds("test")

    train_loader = DataLoader(train_ds, batch_sampler=_make_sampler("main_train", True), num_workers=0)
    val_loader = DataLoader(val_ds, batch_sampler=_make_sampler("main_val", False), num_workers=0)
    test_loader = DataLoader(test_ds, batch_sampler=_make_sampler("test", False), num_workers=0)

    # ── Lightning module (loads pretrain checkpoint via cfg) ───────────
    module = BioBlobsLightningModule(cfg, args.num_classes)

    total = sum(p.numel() for p in module.parameters() if p.requires_grad)
    logger.success("Trainable parameters: {:,}", total)

    # ── Trainer ─────────────────────────────────────────────────────────
    ckpt_cb = ModelCheckpoint(
        dirpath=str(output_dir),
        filename="best-{epoch:02d}-{val_acc:.4f}",
        monitor="val_acc",
        mode="max",
        save_top_k=1,
        save_last=False,
    )
    callbacks = [ckpt_cb, LearningRateMonitor(logging_interval="epoch")]
    trainer = pl.Trainer(
        max_epochs=args.epochs,
        callbacks=callbacks,
        accelerator="auto",
        devices=1,
        log_every_n_steps=10,
        deterministic=True,
        default_root_dir=str(output_dir),
    )

    trainer.fit(module, train_loader, val_loader)
    test_results = trainer.test(module, test_loader)

    summary = {
        "seed": args.seed,
        "best_val_acc": float(ckpt_cb.best_model_score) if ckpt_cb.best_model_score is not None else None,
        "best_checkpoint_path": ckpt_cb.best_model_path,
        "test_results": test_results,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    logger.success("Done. Best val_acc: {}", summary["best_val_acc"])


if __name__ == "__main__":
    main()
