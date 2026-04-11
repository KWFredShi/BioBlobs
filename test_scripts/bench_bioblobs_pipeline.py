#!/usr/bin/env python
"""
Benchmark script for the BioBlobs training pipeline.

Generates pseudo protein-graph data and measures wall-clock time for each
pipeline stage (encoder, partitioner, MIL decoder) as well as the full
forward + backward pass.

Variants tested:
  A) ESM2-static (pass-through) + BioBlobsPartitioner + MIL Decoder
  B) GearNet-ESM encoder          + BioBlobsPartitioner + MIL Decoder

Usage:
    python test_scripts/bench_bioblobs_pipeline.py [--device cuda] [--warmup 5] [--iters 30]

After applying an optimisation, re-run this script and compare the printed
table to the previous run.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Batch, Data

# ---------------------------------------------------------------------------
# Project imports
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bioblobs.modules.partitioners.bioblobs import BioBlobsPartitioner
from bioblobs.modules.decoders.mil_decoder import MILDecoder
from bioblobs.modules.encoders.gearnet_encoder import GearNetEncoder

# ---------------------------------------------------------------------------
# Pseudo-data generation
# ---------------------------------------------------------------------------

def make_pseudo_protein_esm2(
    num_nodes: int,
    feature_dim: int,
    device: str,
) -> Data:
    """Create one pseudo protein for the ESM2-static pipeline.

    ESM2-static encoder is a pass-through — it expects ``node_features``
    to already be present.  BioBlobsPartitioner also needs ``x`` (Ca coords)
    and ``mask``.
    """
    node_features = torch.randn(num_nodes, feature_dim, device=device)
    x_ca = torch.randn(num_nodes, 3, device=device) * 15.0  # Angstrom-scale
    mask = torch.ones(num_nodes, dtype=torch.bool, device=device)
    edge_index = torch.empty(2, 0, dtype=torch.long, device=device)
    label = torch.randint(0, 10, (1,), device=device).squeeze()
    return Data(
        node_features=node_features,
        x=x_ca,
        mask=mask,
        edge_index=edge_index,
        y=label,
    )


def make_pseudo_protein_gearnet_esm(
    num_nodes: int,
    esm_dim: int,
    k_neighbours: int,
    device: str,
) -> Data:
    """Create one pseudo protein for the GearNet-ESM pipeline.

    GearNetEncoder expects ``node_feat`` (one-hot AA + ESM2 concat),
    ``edge_index``, ``edge_feat``, ``edge_type``, ``batch``, and ``x``.
    """
    aa_onehot = F.one_hot(
        torch.randint(0, 21, (num_nodes,), device=device), num_classes=21
    ).float()
    esm_feat = torch.randn(num_nodes, esm_dim, device=device)
    node_feat = torch.cat([aa_onehot, esm_feat], dim=-1)  # [N, 661]

    x_ca = torch.randn(num_nodes, 3, device=device) * 15.0
    mask = torch.ones(num_nodes, dtype=torch.bool, device=device)

    # Build knn-style edges (random for benchmark purposes)
    k = min(k_neighbours, num_nodes - 1) if num_nodes > 1 else 0
    if k > 0:
        src = torch.arange(num_nodes, device=device).repeat_interleave(k)
        # Random neighbours (not true knn — just to create realistic edge counts)
        dst = torch.stack(
            [torch.randperm(num_nodes, device=device)[:k] for _ in range(num_nodes)]
        ).reshape(-1)
        edge_index = torch.stack([src, dst], dim=0)
    else:
        edge_index = torch.empty(2, 0, dtype=torch.long, device=device)

    num_edges = edge_index.size(1)
    # GearNet edge features: aa_src(21) + aa_dst(21) + edge_type(5) + seq_dist(11) + spatial(1) = 59
    edge_feat = torch.randn(num_edges, 59, device=device)
    edge_type = torch.randint(0, 5, (num_edges,), device=device)

    label = torch.randint(0, 10, (1,), device=device).squeeze()
    return Data(
        node_feat=node_feat,
        x=x_ca,
        mask=mask,
        edge_index=edge_index,
        edge_feat=edge_feat,
        edge_type=edge_type,
        y=label,
    )


def build_batch(
    data_list: List[Data],
    device: str,
) -> Batch:
    """Collate a list of Data objects into a PyG Batch on ``device``."""
    batch = Batch.from_data_list(data_list)
    return batch.to(device)


# ---------------------------------------------------------------------------
# Size distribution — mimics real protein length variance
# ---------------------------------------------------------------------------

def sample_protein_sizes(
    batch_size: int,
    mean: int = 300,
    std: int = 150,
    lo: int = 30,
    hi: int = 800,
) -> List[int]:
    """Sample protein sizes from a clipped normal distribution."""
    sizes = torch.normal(float(mean), float(std), size=(batch_size,))
    sizes = sizes.clamp(lo, hi).int().tolist()
    return sizes


# ---------------------------------------------------------------------------
# Timer helper
# ---------------------------------------------------------------------------

class Timer:
    """Accumulates timings for named regions."""

    def __init__(self, device: str):
        self.device = device
        self.records: Dict[str, List[float]] = {}

    @contextmanager
    def region(self, name: str):
        if "cuda" in self.device:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        yield
        if "cuda" in self.device:
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        self.records.setdefault(name, []).append(elapsed)

    def summary(self) -> Dict[str, Dict[str, float]]:
        out = {}
        for name, times in self.records.items():
            arr = times
            out[name] = {
                "mean_ms": 1000 * sum(arr) / len(arr),
                "std_ms": 1000 * (sum((t - sum(arr) / len(arr)) ** 2 for t in arr) / max(len(arr) - 1, 1)) ** 0.5,
                "min_ms": 1000 * min(arr),
                "max_ms": 1000 * max(arr),
                "n": len(arr),
            }
        return out


# ---------------------------------------------------------------------------
# Pipeline A: ESM2-static + BioBlobsPartitioner + MIL
# ---------------------------------------------------------------------------

def bench_esm2_static_pipeline(
    *,
    batch_size: int,
    feature_dim: int,
    num_blobs: int,
    num_classes: int,
    device: str,
    warmup: int,
    iters: int,
    seed: int,
) -> Dict[str, Dict[str, float]]:
    torch.manual_seed(seed)

    partitioner = BioBlobsPartitioner(
        input_dim=feature_dim,
        num_blobs_per_protein=num_blobs,
        seed_radius=12.0,
    ).to(device)

    decoder = MILDecoder(
        input_dim=feature_dim,
        num_classes=num_classes,
        num_blobs_per_protein=num_blobs,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    params = list(partitioner.parameters()) + list(decoder.parameters())
    optimizer = torch.optim.Adam(params, lr=1e-3)

    timer = Timer(device)

    for iteration in range(warmup + iters):
        is_warmup = iteration < warmup

        sizes = sample_protein_sizes(batch_size)
        data_list = [
            make_pseudo_protein_esm2(n, feature_dim, device="cpu") for n in sizes
        ]
        batch = build_batch(data_list, device)

        # --- Encoder (pass-through for ESM2-static) ---
        if not is_warmup:
            with timer.region("encoder"):
                pass  # node_features already present
        # (no op — node_features set by featurizer)

        # --- Partitioner ---
        if not is_warmup:
            with timer.region("partitioner"):
                batch = partitioner(batch)
        else:
            batch = partitioner(batch)

        # --- MIL Decoder ---
        if not is_warmup:
            with timer.region("mil_decoder"):
                logits, extra = decoder(batch)
        else:
            logits, extra = decoder(batch)

        # --- Loss + backward ---
        labels = batch.y.long()
        task_loss = criterion(logits, labels)
        loss = task_loss
        if hasattr(batch, "partitioner_loss") and batch.partitioner_loss is not None:
            loss = loss + batch.partitioner_loss

        if not is_warmup:
            with timer.region("backward"):
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        else:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        # --- Full iteration (data-gen + all stages) ---
        # measured separately below

    # Now measure full iteration
    timer2 = Timer(device)
    for _ in range(iters):
        with timer2.region("full_iteration"):
            sizes = sample_protein_sizes(batch_size)
            data_list = [
                make_pseudo_protein_esm2(n, feature_dim, device="cpu") for n in sizes
            ]
            batch = build_batch(data_list, device)
            batch = partitioner(batch)
            logits, extra = decoder(batch)
            labels = batch.y.long()
            task_loss = criterion(logits, labels)
            loss = task_loss
            if hasattr(batch, "partitioner_loss") and batch.partitioner_loss is not None:
                loss = loss + batch.partitioner_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    combined = timer.summary()
    combined.update(timer2.summary())
    return combined


# ---------------------------------------------------------------------------
# Pipeline B: GearNet-ESM + BioBlobsPartitioner + MIL
# ---------------------------------------------------------------------------

def bench_gearnet_esm_pipeline(
    *,
    batch_size: int,
    esm_dim: int,
    hidden_dim: int,
    num_blobs: int,
    num_classes: int,
    device: str,
    warmup: int,
    iters: int,
    seed: int,
) -> Dict[str, Dict[str, float]]:
    torch.manual_seed(seed)

    encoder = GearNetEncoder(
        node_in_dim=21 + esm_dim,  # 661
        edge_in_dim=59,
        hidden_dim=hidden_dim,
        num_layers=6,
        num_relation=5,
        drop_rate=0.1,
        short_cut=True,
    ).to(device)

    partitioner = BioBlobsPartitioner(
        input_dim=hidden_dim,
        num_blobs_per_protein=num_blobs,
        seed_radius=12.0,
    ).to(device)

    decoder = MILDecoder(
        input_dim=hidden_dim,
        num_classes=num_classes,
        num_blobs_per_protein=num_blobs,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    params = (
        list(encoder.parameters())
        + list(partitioner.parameters())
        + list(decoder.parameters())
    )
    optimizer = torch.optim.Adam(params, lr=1e-3)

    timer = Timer(device)
    k_neighbours = 8  # match eps_8 edge density roughly

    for iteration in range(warmup + iters):
        is_warmup = iteration < warmup

        sizes = sample_protein_sizes(batch_size)
        data_list = [
            make_pseudo_protein_gearnet_esm(n, esm_dim, k_neighbours, device="cpu")
            for n in sizes
        ]

        if not is_warmup:
            with timer.region("data_collate"):
                batch = build_batch(data_list, device)
        else:
            batch = build_batch(data_list, device)

        # --- Encoder ---
        if not is_warmup:
            with timer.region("encoder"):
                batch = encoder(batch)
        else:
            batch = encoder(batch)

        # --- Partitioner ---
        if not is_warmup:
            with timer.region("partitioner"):
                batch = partitioner(batch)
        else:
            batch = partitioner(batch)

        # --- MIL Decoder ---
        if not is_warmup:
            with timer.region("mil_decoder"):
                logits, extra = decoder(batch)
        else:
            logits, extra = decoder(batch)

        # --- Loss + backward ---
        labels = batch.y.long()
        task_loss = criterion(logits, labels)
        loss = task_loss
        if hasattr(batch, "partitioner_loss") and batch.partitioner_loss is not None:
            loss = loss + batch.partitioner_loss

        if not is_warmup:
            with timer.region("backward"):
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        else:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    # Full iteration
    timer2 = Timer(device)
    for _ in range(iters):
        with timer2.region("full_iteration"):
            sizes = sample_protein_sizes(batch_size)
            data_list = [
                make_pseudo_protein_gearnet_esm(n, esm_dim, k_neighbours, device="cpu")
                for n in sizes
            ]
            batch = build_batch(data_list, device)
            batch = encoder(batch)
            batch = partitioner(batch)
            logits, extra = decoder(batch)
            labels = batch.y.long()
            task_loss = criterion(logits, labels)
            loss = task_loss
            if hasattr(batch, "partitioner_loss") and batch.partitioner_loss is not None:
                loss = loss + batch.partitioner_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    combined = timer.summary()
    combined.update(timer2.summary())
    return combined


# ---------------------------------------------------------------------------
# Pretty-print
# ---------------------------------------------------------------------------

def print_table(title: str, results: Dict[str, Dict[str, float]]) -> None:
    order = ["data_collate", "encoder", "partitioner", "mil_decoder", "backward", "full_iteration"]
    rows = [k for k in order if k in results]
    # include any extra keys not in the predefined order
    for k in results:
        if k not in rows:
            rows.append(k)

    print()
    print("=" * 72)
    print(f"  {title}")
    print("=" * 72)
    header = f"{'stage':<20s} {'mean(ms)':>10s} {'std(ms)':>10s} {'min(ms)':>10s} {'max(ms)':>10s} {'n':>5s}"
    print(header)
    print("-" * 72)
    for name in rows:
        s = results[name]
        print(
            f"{name:<20s} {s['mean_ms']:10.2f} {s['std_ms']:10.2f} "
            f"{s['min_ms']:10.2f} {s['max_ms']:10.2f} {int(s['n']):5d}"
        )
    print("-" * 72)

    # Print breakdown percentages (excluding full_iteration)
    stage_keys = [k for k in rows if k != "full_iteration"]
    total = sum(results[k]["mean_ms"] for k in stage_keys)
    if total > 0:
        print(f"\n  Component breakdown (sum of stages = {total:.1f} ms):")
        for k in stage_keys:
            pct = 100.0 * results[k]["mean_ms"] / total
            bar_len = int(pct / 2)
            bar = "#" * bar_len
            print(f"    {k:<20s} {pct:5.1f}%  {bar}")
    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Benchmark BioBlobs pipeline")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--num-blobs", type=int, default=5)
    parser.add_argument("--num-classes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--pipeline",
        choices=["esm2", "gearnet", "both"],
        default="both",
        help="Which pipeline variant(s) to benchmark",
    )
    args = parser.parse_args()

    print(f"\nDevice: {args.device}")
    print(f"Batch size: {args.batch_size}")
    print(f"Warmup iterations: {args.warmup}")
    print(f"Timed iterations: {args.iters}")
    print(f"Num blobs/protein: {args.num_blobs}")
    print(f"Num classes: {args.num_classes}")
    if "cuda" in args.device and torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name()}")
        print(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # --- Pipeline A: ESM2-static ---
    if args.pipeline in ("esm2", "both"):
        esm2_feature_dim = 640  # ESM2-t30-150M output dim
        results_a = bench_esm2_static_pipeline(
            batch_size=args.batch_size,
            feature_dim=esm2_feature_dim,
            num_blobs=args.num_blobs,
            num_classes=args.num_classes,
            device=args.device,
            warmup=args.warmup,
            iters=args.iters,
            seed=args.seed,
        )
        print_table(
            f"Pipeline A: ESM2-static (dim={esm2_feature_dim}) + BioBlobsPartitioner + MIL",
            results_a,
        )

    # --- Pipeline B: GearNet-ESM ---
    if args.pipeline in ("gearnet", "both"):
        esm_dim = 640
        hidden_dim = 512
        results_b = bench_gearnet_esm_pipeline(
            batch_size=args.batch_size,
            esm_dim=esm_dim,
            hidden_dim=hidden_dim,
            num_blobs=args.num_blobs,
            num_classes=args.num_classes,
            device=args.device,
            warmup=args.warmup,
            iters=args.iters,
            seed=args.seed,
        )
        print_table(
            f"Pipeline B: GearNet-ESM (hidden={hidden_dim}) + BioBlobsPartitioner + MIL",
            results_b,
        )


if __name__ == "__main__":
    main()
