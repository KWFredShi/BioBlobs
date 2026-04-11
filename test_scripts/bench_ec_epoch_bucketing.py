#!/usr/bin/env python
"""Compare one-epoch EC training with standard vs bucketed batching."""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bioblobs.datasets import create_dataloader, get_dataset
from bioblobs.training.baseline_runner import compose_config
from bioblobs.training.train import BioBlobsLightningModule, _prepare_labels
from bioblobs.utils import set_seed


DEFAULT_OVERRIDES = [
    "partitioners=bioblobs",
    "encoders=esm2_static",
    "datasets.test_mode=false",
    "wandb.use_wandb=false",
]


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _extract_batch_node_counts(batch) -> torch.Tensor:
    if hasattr(batch, "ptr") and batch.ptr is not None:
        return (batch.ptr[1:] - batch.ptr[:-1]).detach().cpu()
    return torch.bincount(batch.batch.detach().cpu())


def _train_one_epoch(
    cfg,
    train_dataset,
    num_classes: int,
    device: torch.device,
    *,
    bucket_by_size: bool,
    max_batches: int | None,
) -> dict[str, Any]:
    run_cfg = copy.deepcopy(cfg)
    run_cfg.training.bucket_by_size = bucket_by_size

    set_seed(int(run_cfg.training.seed))
    module = BioBlobsLightningModule(run_cfg, num_classes).to(device)
    module.train()

    partitioner = getattr(module.model, "partitioner", None)
    if partitioner is not None and hasattr(partitioner, "set_epoch"):
        partitioner.set_epoch(0)

    optimizer = torch.optim.Adam(
        module.model.parameters(),
        lr=float(run_cfg.training.lr),
        weight_decay=float(run_cfg.training.weight_decay),
    )
    loader = create_dataloader(
        train_dataset,
        run_cfg.training.batch_size,
        run_cfg.training.num_workers,
        shuffle=True,
        loader_cfg=run_cfg.training,
    )

    step_times_ms: list[float] = []
    batch_sizes: list[int] = []
    total_nodes_per_batch: list[int] = []
    max_nodes_per_batch: list[int] = []
    padding_multipliers: list[float] = []
    padding_fractions: list[float] = []

    _sync(device)
    epoch_t0 = time.perf_counter()
    for batch_idx, batch in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break

        node_counts = _extract_batch_node_counts(batch)
        batch_size = int(node_counts.numel())
        total_nodes = int(node_counts.sum().item())
        max_nodes = int(node_counts.max().item()) if batch_size > 0 else 0
        padded_nodes = batch_size * max_nodes

        batch_sizes.append(batch_size)
        total_nodes_per_batch.append(total_nodes)
        max_nodes_per_batch.append(max_nodes)
        padding_multipliers.append(padded_nodes / max(total_nodes, 1))
        padding_fractions.append(1.0 - (total_nodes / max(padded_nodes, 1)))

        _sync(device)
        step_t0 = time.perf_counter()

        batch = batch.to(device)
        logits, extra = module(batch)
        labels = _prepare_labels(
            batch.y,
            logits,
            problem_type=module.problem_type,
            num_classes=module.num_classes,
        )

        loss = module._compute_task_loss(logits, labels)
        if module.has_partitioner:
            partitioner_loss = module._compute_partitioner_loss(extra)
            if partitioner_loss is not None:
                loss = loss + partitioner_loss

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        _sync(device)
        step_times_ms.append(1000.0 * (time.perf_counter() - step_t0))

    _sync(device)
    epoch_seconds = time.perf_counter() - epoch_t0

    return {
        "bucket_by_size": bucket_by_size,
        "num_batches": len(step_times_ms),
        "epoch_seconds": epoch_seconds,
        "mean_step_ms": sum(step_times_ms) / max(len(step_times_ms), 1),
        "mean_batch_size": sum(batch_sizes) / max(len(batch_sizes), 1),
        "mean_total_nodes": sum(total_nodes_per_batch) / max(len(total_nodes_per_batch), 1),
        "mean_max_nodes": sum(max_nodes_per_batch) / max(len(max_nodes_per_batch), 1),
        "mean_padding_multiplier": (
            sum(padding_multipliers) / max(len(padding_multipliers), 1)
        ),
        "mean_padding_fraction": (
            sum(padding_fractions) / max(len(padding_fractions), 1)
        ),
    }


def _print_result_table(results: list[dict[str, Any]]) -> None:
    print()
    print("=" * 96)
    print("  EC One-Epoch Training Comparison")
    print("=" * 96)
    header = (
        f"{'mode':<14s} {'epoch(s)':>10s} {'step(ms)':>10s} {'batches':>8s} "
        f"{'mean_max_N':>12s} {'mean_total_N':>13s} {'pad_x':>10s} {'pad_%':>9s}"
    )
    print(header)
    print("-" * 96)
    for result in results:
        mode = "bucketed" if result["bucket_by_size"] else "standard"
        print(
            f"{mode:<14s} "
            f"{result['epoch_seconds']:10.2f} "
            f"{result['mean_step_ms']:10.2f} "
            f"{result['num_batches']:8d} "
            f"{result['mean_max_nodes']:12.1f} "
            f"{result['mean_total_nodes']:13.1f} "
            f"{result['mean_padding_multiplier']:10.3f} "
            f"{100.0 * result['mean_padding_fraction']:8.1f}%"
        )
    print("-" * 96)
    print()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare EC one-epoch training with standard vs bucketed batching"
    )
    parser.add_argument("--config-name", default="config_mil")
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="Additional Hydra overrides (repeatable)",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Training device: auto, cpu, or cuda",
    )
    parser.add_argument(
        "--mode",
        choices=["standard", "bucketed", "both"],
        default="both",
        help="Which batching mode(s) to benchmark",
    )
    parser.add_argument(
        "--max-batches",
        type=int,
        default=None,
        help="Optional cap on the number of train batches per mode",
    )
    parser.add_argument(
        "--json-output",
        type=str,
        default=None,
        help="Optional path to write raw benchmark results as JSON",
    )
    args = parser.parse_args()

    overrides = list(DEFAULT_OVERRIDES) + list(args.override)
    cfg = compose_config(args.config_name, overrides=overrides)
    device = _resolve_device(args.device)

    print(f"Device: {device}")
    print(f"Config: {args.config_name}")
    print(f"Overrides: {overrides}")
    if args.max_batches is not None:
        print(f"Max batches per mode: {args.max_batches}")

    train_dataset, _, _, num_classes = get_dataset(cfg)
    print(f"Train dataset size: {len(train_dataset)}")
    print(
        f"Train mean node count: {sum(train_dataset.node_counts) / max(len(train_dataset.node_counts), 1):.1f}"
    )
    print(
        f"Train node count range: {min(train_dataset.node_counts)} - {max(train_dataset.node_counts)}"
    )

    requested_modes: list[bool]
    if args.mode == "standard":
        requested_modes = [False]
    elif args.mode == "bucketed":
        requested_modes = [True]
    else:
        requested_modes = [False, True]

    results = []
    for bucket_by_size in requested_modes:
        mode_name = "bucketed" if bucket_by_size else "standard"
        print(f"\nRunning {mode_name} mode...")
        results.append(
            _train_one_epoch(
                cfg,
                train_dataset,
                num_classes,
                device,
                bucket_by_size=bucket_by_size,
                max_batches=args.max_batches,
            )
        )

    _print_result_table(results)

    if args.json_output:
        output_path = Path(args.json_output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "config_name": args.config_name,
            "device": str(device),
            "overrides": overrides,
            "results": results,
        }
        output_path.write_text(json.dumps(payload, indent=2))
        print(f"Wrote JSON results to {output_path}")


if __name__ == "__main__":
    main()
