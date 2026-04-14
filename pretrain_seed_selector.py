"""
Pretrain encoder + seed selector on VenusX residue-level annotations.

Teaches the seed selector to score functional-region residues highly before
the downstream classification task. All downstream seeds share this pretrained
checkpoint, improving blob consistency.

Usage:
    python pretrain_seed_selector.py
    python pretrain_seed_selector.py datasets.target=Dom pretrain.epochs=20
    python pretrain_seed_selector.py datasets.target=Act pretrain.epochs=30
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import hydra
from omegaconf import DictConfig, OmegaConf
from torch_geometric.loader import DataLoader
from torch_scatter import scatter_softmax
from loguru import logger
from pathlib import Path

from bioblobs.datasets.venusx_dataset import load_prepared_structures
from bioblobs.datasets.featurizers import build_featurizer
from bioblobs.datasets.proteinshake_dataset import ProteinClassificationDataset
from bioblobs.modules.encoders.config import resolve_encoder_name, sanitize_encoder_cfg
from bioblobs.utils import set_seed
from hydra.utils import instantiate


class SeedSelectorPretrainModule(nn.Module):
    """Encoder + seed selector for pretraining on residue-level labels."""

    def __init__(self, encoder, seed_hidden_dim: int = 128):
        super().__init__()
        self.encoder = encoder
        output_dim = encoder.get_output_dim()
        self.seed_selector = nn.Sequential(
            nn.LayerNorm(output_dim),
            nn.Linear(output_dim, seed_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(seed_hidden_dim, 1),
        )

    def forward(self, batch_data):
        batch_data = self.encoder(batch_data)
        seed_logits = self.seed_selector(batch_data.node_features).squeeze(-1)
        return seed_logits, batch_data


def alignment_loss(
    seed_logits: torch.Tensor,
    residue_target: torch.Tensor,
    batch: torch.Tensor,
    valid_mask: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    Push seed selector scores toward annotated residues.

    For each protein, compute softmax over valid residues, then maximize
    the total probability mass on target residues.

    Args:
        seed_logits: [num_nodes] per-residue scores
        residue_target: [num_nodes] binary labels (1 = functional region)
        batch: [num_nodes] graph assignment
        valid_mask: [num_nodes] valid residue mask
        eps: numerical stability

    Returns:
        Scalar loss (lower = better alignment of seeds with targets).
    """
    # Mask out invalid residues
    masked_logits = seed_logits.clone()
    masked_logits[~valid_mask] = float("-inf")

    # Per-protein softmax over residues
    seed_probs = scatter_softmax(masked_logits, batch, dim=0)
    seed_probs = seed_probs * valid_mask.float()

    # Probability mass on target residues, per protein
    target_mass_per_node = seed_probs * residue_target
    batch_size = int(batch.max().item()) + 1
    target_mass = torch.zeros(batch_size, device=batch.device)
    target_mass.scatter_add_(0, batch, target_mass_per_node)

    # Check which proteins have any target residues
    has_target = torch.zeros(batch_size, device=batch.device)
    has_target.scatter_add_(0, batch, residue_target)
    has_target = has_target > 0

    if not has_target.any():
        return torch.tensor(0.0, device=batch.device, requires_grad=True)

    # -log(target_mass) for proteins with targets
    loss = -torch.log(target_mass[has_target].clamp(min=eps)).mean()
    return loss


def spread_loss(
    seed_logits: torch.Tensor,
    coords: torch.Tensor,
    batch: torch.Tensor,
    valid_mask: torch.Tensor,
    num_seeds: int = 5,
    margin: float = 8.0,
) -> torch.Tensor:
    """
    Penalize top-K seed residues that are spatially too close.

    Selects the top-K residues by seed_logits per protein, then penalizes
    pairs closer than `margin` Angstroms.

    Args:
        seed_logits: [num_nodes] per-residue scores
        coords: [num_nodes, 3] Ca coordinates
        batch: [num_nodes] graph assignment
        valid_mask: [num_nodes] valid residue mask
        num_seeds: K seeds to select per protein
        margin: minimum distance (Å) between seeds

    Returns:
        Scalar loss (lower = seeds are well-spread).
    """
    batch_size = int(batch.max().item()) + 1
    device = batch.device
    losses = []

    for b in range(batch_size):
        node_mask = (batch == b) & valid_mask
        if node_mask.sum() < 2:
            continue

        logits_b = seed_logits[node_mask]
        coords_b = coords[node_mask]

        k = min(num_seeds, logits_b.size(0))
        _, top_idx = logits_b.topk(k)
        seed_coords = coords_b[top_idx]  # [K, 3]

        if k < 2:
            continue

        # Pairwise distances between seeds
        dists = torch.cdist(seed_coords.unsqueeze(0), seed_coords.unsqueeze(0)).squeeze(0)

        # Upper triangle only (avoid double counting and self-distances)
        mask = torch.triu(torch.ones(k, k, device=device, dtype=torch.bool), diagonal=1)
        pair_dists = dists[mask]

        # Penalize pairs closer than margin
        violations = F.relu(margin - pair_dists)
        if violations.numel() > 0:
            losses.append(violations.mean())

    if not losses:
        return torch.tensor(0.0, device=device, requires_grad=True)

    return torch.stack(losses).mean()


@hydra.main(version_base="1.1", config_path="conf", config_name="pretrain_seed_selector")
def main(cfg: DictConfig):
    print("=" * 70)
    logger.info("Seed Selector Pretraining on VenusX")
    print("=" * 70)
    logger.info("Configuration:\n{}", OmegaConf.to_yaml(cfg))

    set_seed(cfg.pretrain.get("seed", 42))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Using device: {}", device)

    # ── Load VenusX dataset ──────────────────────────────────────────────
    logger.info("Loading VenusX dataset (target={})...", cfg.datasets.target)
    structures, num_classes = load_prepared_structures(cfg)

    logger.success("Train: {} samples", len(structures.get("train", [])))
    logger.success("Val: {} samples", len(structures.get("val", [])))

    # ── Build featurizer and datasets ────────────────────────────────────
    # Set encoder name in datasets config for featurizer selection
    encoder_name = resolve_encoder_name(cfg.encoders)
    ds_cfg = cfg.datasets
    if not ds_cfg.get("encoder"):
        OmegaConf.update(cfg, "datasets.encoder", encoder_name)

    featurizer = build_featurizer(cfg)

    train_dataset = ProteinClassificationDataset(
        structures["train"], num_classes=num_classes, featurizer=featurizer,
    )
    val_dataset = ProteinClassificationDataset(
        structures["val"], num_classes=num_classes, featurizer=featurizer,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.pretrain.batch_size,
        shuffle=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.pretrain.batch_size,
        shuffle=False,
        num_workers=0,
    )

    # ── Build model ──────────────────────────────────────────────────────
    encoder = instantiate(sanitize_encoder_cfg(cfg.encoders))
    model = SeedSelectorPretrainModule(
        encoder=encoder,
        seed_hidden_dim=cfg.pretrain.seed_hidden_dim,
    ).to(device)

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

    # ── Training loop ────────────────────────────────────────────────────
    beta = cfg.pretrain.beta_spread
    num_seeds = cfg.pretrain.num_seeds
    spread_margin = cfg.pretrain.spread_margin
    best_val_loss = float("inf")
    best_epoch = -1
    patience = cfg.pretrain.get("patience", 15)
    epochs_without_improvement = 0
    checkpoint_path = Path(cfg.pretrain.checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(cfg.pretrain.epochs):
        # ── Train ────────────────────────────────────────────────────────
        model.train()
        train_losses = []

        for batch in train_loader:
            batch = batch.to(device)
            seed_logits, encoded_batch = model(batch)

            residue_target = batch.residue_target.float()
            valid_mask = batch.mask if hasattr(batch, "mask") else torch.ones(
                batch.num_nodes, dtype=torch.bool, device=device
            )

            l_align = alignment_loss(seed_logits, residue_target, batch.batch, valid_mask)
            l_spread = spread_loss(
                seed_logits, batch.x, batch.batch, valid_mask,
                num_seeds=num_seeds, margin=spread_margin,
            )
            loss = l_align + beta * l_spread

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        avg_train = sum(train_losses) / max(len(train_losses), 1)

        # ── Validate ─────────────────────────────────────────────────────
        model.eval()
        val_losses = []
        val_precisions = []

        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)
                seed_logits, _ = model(batch)

                residue_target = batch.residue_target.float()
                valid_mask = batch.mask if hasattr(batch, "mask") else torch.ones(
                    batch.num_nodes, dtype=torch.bool, device=device
                )

                l_align = alignment_loss(seed_logits, residue_target, batch.batch, valid_mask)
                l_spread = spread_loss(
                    seed_logits, batch.x, batch.batch, valid_mask,
                    num_seeds=num_seeds, margin=spread_margin,
                )
                val_losses.append((l_align + beta * l_spread).item())

                # Precision: fraction of top-K seeds that land on target residues
                batch_size = int(batch.batch.max().item()) + 1
                for b in range(batch_size):
                    node_mask = (batch.batch == b) & valid_mask
                    if node_mask.sum() == 0:
                        continue
                    logits_b = seed_logits[node_mask]
                    target_b = residue_target[node_mask]
                    k = min(num_seeds, logits_b.size(0))
                    _, top_idx = logits_b.topk(k)
                    precision = target_b[top_idx].mean().item()
                    val_precisions.append(precision)

        avg_val = sum(val_losses) / max(len(val_losses), 1)
        avg_precision = sum(val_precisions) / max(len(val_precisions), 1)

        if scheduler is not None:
            scheduler.step()

        current_lr = optimizer.param_groups[0]["lr"]
        logger.info(
            "Epoch {:3d}/{} | lr: {:.5f} | train_loss: {:.4f} | val_loss: {:.4f} | seed_precision@{}: {:.3f}",
            epoch + 1, cfg.pretrain.epochs, current_lr, avg_train, avg_val, num_seeds, avg_precision,
        )

        # Save best checkpoint
        if avg_val < best_val_loss:
            best_val_loss = avg_val
            best_epoch = epoch + 1
            epochs_without_improvement = 0
            torch.save(
                {
                    "encoder": model.encoder.state_dict(),
                    "seed_selector": model.seed_selector.state_dict(),
                    "epoch": epoch,
                    "val_loss": avg_val,
                    "seed_precision": avg_precision,
                    "config": OmegaConf.to_container(cfg, resolve=True),
                },
                checkpoint_path,
            )
            logger.success("Saved best checkpoint (val_loss={:.4f})", avg_val)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                logger.warning(
                    "No improvement for {} epochs; early stopping at epoch {}.",
                    patience, epoch + 1,
                )
                break

    logger.success(
        "Pretraining complete. Best val_loss: {:.4f} at epoch {}",
        best_val_loss, best_epoch,
    )
    logger.info("Checkpoint: {}", checkpoint_path)


if __name__ == "__main__":
    main()
