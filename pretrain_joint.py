"""
Joint pretraining: full BioBlobs pipeline + residue-level alignment aux loss.

Phase 1 of the semi-supervised consistency experiment.

- Pretrain on a small pooled VenusX subset (10% labeled fraction across all
  5 categories: Act, BindI, Evo, Motif, Dom).
- Loss: main classification CE + residue-alignment + spread + partitioner_loss.
- Saves full encoder + partitioner + decoder state for downstream loading.

Usage:
    python pretrain_joint.py
"""

from __future__ import annotations

from pathlib import Path

import hydra
import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf
from torch_geometric.loader import DataLoader
from torch_scatter import scatter_softmax
from loguru import logger
from hydra.utils import instantiate

from bioblobs.datasets.venusx_pooled import save_pooled_token_map, stream_pool_to_shards
from bioblobs.datasets.featurizers import build_featurizer
from bioblobs.datasets.streaming_dataset import (
    ShardBatchSampler,
    ShardedStreamingDataset,
)
from bioblobs.utils import set_seed
from bioblobs_framework import BioBlobsFramework


def alignment_loss(
    seed_logits: torch.Tensor,
    residue_target: torch.Tensor,
    batch: torch.Tensor,
    valid_mask: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Residue-level alignment loss, applied to the dense seed_logits."""
    masked = seed_logits.masked_fill(~valid_mask, float("-inf"))
    seed_probs = F.softmax(masked, dim=-1)  # [B, N]
    seed_probs = seed_probs * valid_mask.float()

    # residue_target arrives flattened ([num_nodes]); convert to dense [B, N].
    from torch_geometric.utils import to_dense_batch
    dense_target, _ = to_dense_batch(residue_target.float(), batch)

    target_mass = (seed_probs * dense_target).sum(dim=-1)  # [B]
    has_target = dense_target.sum(dim=-1) > 0
    if not has_target.any():
        return torch.tensor(0.0, device=seed_logits.device, requires_grad=True)

    return -torch.log(target_mass[has_target].clamp(min=eps)).mean()


def spread_loss(
    seed_logits: torch.Tensor,
    coords: torch.Tensor,
    batch: torch.Tensor,
    valid_mask: torch.Tensor,
    num_seeds: int = 5,
    margin: float = 8.0,
) -> torch.Tensor:
    """Penalize top-K seed residues that are spatially too close."""
    from torch_geometric.utils import to_dense_batch
    dense_coords, _ = to_dense_batch(coords, batch)  # [B, N, 3]

    B = seed_logits.size(0)
    losses = []
    device = seed_logits.device
    for b in range(B):
        v = valid_mask[b]
        if v.sum() < 2:
            continue
        logits_b = seed_logits[b][v]
        coords_b = dense_coords[b][v]
        k = min(num_seeds, logits_b.size(0))
        _, top_idx = logits_b.topk(k)
        seed_coords = coords_b[top_idx]
        if k < 2:
            continue
        dists = torch.cdist(seed_coords.unsqueeze(0), seed_coords.unsqueeze(0)).squeeze(0)
        mask = torch.triu(torch.ones(k, k, device=device, dtype=torch.bool), diagonal=1)
        pair_dists = dists[mask]
        violations = F.relu(margin - pair_dists)
        if violations.numel() > 0:
            losses.append(violations.mean())

    if not losses:
        return torch.tensor(0.0, device=device, requires_grad=True)
    return torch.stack(losses).mean()


@hydra.main(version_base="1.1", config_path="conf", config_name="pretrain_joint")
def main(cfg: DictConfig):
    print("=" * 70)
    logger.info("Joint Pretraining (full BioBlobs pipeline + residue aux loss)")
    print("=" * 70)
    logger.info("Config:\n{}", OmegaConf.to_yaml(cfg))

    set_seed(cfg.pretrain.get("seed", 42))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: {}", device)

    # ── Stream-shard pooled VenusX (one target at a time → disk) ───────
    out_dir = Path(cfg.pretrain.checkpoint_path).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    shards_dir = out_dir / "shards"
    shard_size = int(cfg.pretrain.get("shard_size", 1000))

    manifest, token_map = stream_pool_to_shards(
        cfg_base=cfg,
        out_dir=shards_dir,
        targets=tuple(cfg.pretrain.get("targets", ("Act", "BindI", "Evo", "Motif", "Dom"))),
        pretrain_fraction=cfg.pretrain.get("pretrain_fraction", 0.1),
        seed=cfg.pretrain.get("split_seed", 42),
        shard_size=shard_size,
    )
    num_classes = len(token_map)

    save_pooled_token_map(token_map, str(out_dir / "pooled_token_map.json"))
    OmegaConf.save(cfg, out_dir / "resolved_config.yaml", resolve=True)
    logger.success("Saved token map + resolved config to {}", out_dir)

    # ── Build streaming datasets ────────────────────────────────────────
    if "encoder" not in cfg.datasets:
        OmegaConf.update(cfg, "datasets.encoder", "gvp", merge=False)
    featurizer = build_featurizer(cfg)

    def _make_ds(split):
        m = manifest[split]
        return ShardedStreamingDataset(
            shard_paths=m["shard_paths"],
            shard_size=m["shard_size"],
            total_items=m["total_items"],
            num_classes=num_classes,
            featurizer=featurizer,
            cache_size=2,
            node_counts=m["node_counts"],
        )

    train_ds = _make_ds("pretrain_train")
    val_ds = _make_ds("pretrain_val")

    train_sampler = ShardBatchSampler(
        shard_size=manifest["pretrain_train"]["shard_size"],
        total_items=manifest["pretrain_train"]["total_items"],
        batch_size=cfg.pretrain.batch_size,
        shuffle=True, seed=cfg.pretrain.get("seed", 42),
    )
    val_sampler = ShardBatchSampler(
        shard_size=manifest["pretrain_val"]["shard_size"],
        total_items=manifest["pretrain_val"]["total_items"],
        batch_size=cfg.pretrain.batch_size,
        shuffle=False, seed=0,
    )
    train_loader = DataLoader(train_ds, batch_sampler=train_sampler, num_workers=0)
    val_loader = DataLoader(val_ds, batch_sampler=val_sampler, num_workers=0)

    # ── Build framework ────────────────────────────────────────────────
    model = BioBlobsFramework(cfg, num_classes).to(device)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info("Trainable parameters: {:,}", total_params)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg.pretrain.lr,
        weight_decay=cfg.pretrain.get("weight_decay", 0.0),
    )
    scheduler = None
    if cfg.pretrain.get("use_cosine_schedule", False):
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cfg.pretrain.epochs, eta_min=cfg.pretrain.lr * 0.01,
        )

    lambda_align = cfg.pretrain.lambda_align
    lambda_spread = cfg.pretrain.lambda_spread
    spread_margin = cfg.pretrain.spread_margin
    num_seeds = cfg.pretrain.num_seeds
    patience = cfg.pretrain.patience

    best_val_loss = float("inf")
    best_epoch = -1
    epochs_without_improvement = 0
    ckpt_path = Path(cfg.pretrain.checkpoint_path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    # ── Training loop ──────────────────────────────────────────────────
    for epoch in range(cfg.pretrain.epochs):
        train_sampler.set_epoch(epoch)
        model.train()
        train_losses = {"total": [], "ce": [], "align": [], "spread": []}
        for batch in train_loader:
            batch = batch.to(device)
            logits, extra = model(batch)

            l_ce = F.cross_entropy(logits, batch.y)

            seed_logits = extra.get("seed_logits_dense")
            valid_mask = extra.get("valid_mask_dense")
            if seed_logits is None or valid_mask is None:
                raise RuntimeError("Partitioner did not expose seed_logits_dense — check pipeline_ops")

            l_align = alignment_loss(seed_logits, batch.residue_target, batch.batch, valid_mask)
            l_spread = spread_loss(seed_logits, batch.x, batch.batch, valid_mask,
                                   num_seeds=num_seeds, margin=spread_margin)
            l_part = extra.get("partitioner_loss", torch.tensor(0.0, device=device))

            loss = l_ce + lambda_align * l_align + lambda_spread * l_spread + l_part
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_losses["total"].append(loss.item())
            train_losses["ce"].append(l_ce.item())
            train_losses["align"].append(l_align.item())
            train_losses["spread"].append(l_spread.item())

        if scheduler is not None:
            scheduler.step()

        # Validate
        model.eval()
        val_total = []
        val_correct = 0
        val_seen = 0
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)
                logits, extra = model(batch)
                l_ce = F.cross_entropy(logits, batch.y)
                seed_logits = extra["seed_logits_dense"]
                valid_mask = extra["valid_mask_dense"]
                l_align = alignment_loss(seed_logits, batch.residue_target, batch.batch, valid_mask)
                l_spread = spread_loss(seed_logits, batch.x, batch.batch, valid_mask,
                                       num_seeds=num_seeds, margin=spread_margin)
                loss = l_ce + lambda_align * l_align + lambda_spread * l_spread
                val_total.append(loss.item())
                val_correct += (logits.argmax(dim=-1) == batch.y).sum().item()
                val_seen += batch.y.size(0)

        avg_train = sum(train_losses["total"]) / max(len(train_losses["total"]), 1)
        avg_train_ce = sum(train_losses["ce"]) / max(len(train_losses["ce"]), 1)
        avg_train_align = sum(train_losses["align"]) / max(len(train_losses["align"]), 1)
        avg_val = sum(val_total) / max(len(val_total), 1)
        val_acc = val_correct / max(val_seen, 1)

        cur_lr = optimizer.param_groups[0]["lr"]
        logger.info(
            "Epoch {:3d}/{} | lr {:.5f} | train_total {:.4f} (ce {:.4f}, align {:.4f}) | val_total {:.4f} | val_acc {:.4f}",
            epoch + 1, cfg.pretrain.epochs, cur_lr,
            avg_train, avg_train_ce, avg_train_align, avg_val, val_acc,
        )

        if avg_val < best_val_loss:
            best_val_loss = avg_val
            best_epoch = epoch + 1
            epochs_without_improvement = 0
            torch.save(
                {
                    "encoder": model.encoder.state_dict(),
                    "partitioner": model.partitioner.state_dict(),
                    "decoder": model.decoder.state_dict(),
                    "epoch": epoch,
                    "val_loss": avg_val,
                    "val_accuracy": val_acc,
                    "config": OmegaConf.to_container(cfg, resolve=True),
                },
                ckpt_path,
            )
            logger.success("Saved best checkpoint (val_loss={:.4f}, val_acc={:.4f})", avg_val, val_acc)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                logger.warning("Early stopping at epoch {} (no improvement for {})",
                               epoch + 1, patience)
                break

    logger.success("Pretraining complete. Best val_loss {:.4f} at epoch {}",
                   best_val_loss, best_epoch)
    logger.info("Checkpoint: {}", ckpt_path)


if __name__ == "__main__":
    main()
