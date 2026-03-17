"""
Manual smoke test for the EC ProteinShake interpretability browser.

This script does not require a trained checkpoint. It fabricates a small set of
per-protein interpretability exports, builds the browser bundle, optionally
starts a local HTTP server, and probes the key endpoints.

Examples:
    .venv/bin/python test_scripts/smoke_interpretability_browser.py
    .venv/bin/python test_scripts/smoke_interpretability_browser.py --check-only --port 0
    .venv/bin/python test_scripts/smoke_interpretability_browser.py --output-dir /tmp/browser_smoke --open-browser
"""

from __future__ import annotations

import argparse
import csv
import json
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import random
import sys
import threading
import time
from typing import Iterable
from urllib.request import urlopen
import webbrowser

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from bioblobs.analysis.posthoc_blob_interpretability import (
    build_interpretability_browser_bundle,
    build_protein_export,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Synthetic smoke test for the EC interpretability browser."
    )
    parser.add_argument(
        "--output-dir",
        default=str(REPO_ROOT / "outputs" / "smoke_interpretability_browser"),
        help="Directory where synthetic exports and the browser bundle will be written.",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host interface for the local HTTP server.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="HTTP port. Use 0 to auto-select a free port.",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=100,
        help="Maximum number of proteins to sample per split in the browser bundle.",
    )
    parser.add_argument(
        "--sample-seed",
        type=int,
        default=0,
        help="Deterministic random seed for browser sampling and synthetic variation.",
    )
    parser.add_argument(
        "--train-count",
        type=int,
        default=12,
        help="Number of synthetic train proteins to fabricate.",
    )
    parser.add_argument(
        "--val-count",
        type=int,
        default=8,
        help="Number of synthetic validation proteins to fabricate.",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Start the HTTP server just long enough to probe the main endpoints, then exit.",
    )
    parser.add_argument(
        "--open-browser",
        action="store_true",
        help="Open the browser URL with Python's webbrowser module after the server starts.",
    )
    return parser.parse_args()


def _write_pdb(path: Path, *, residue_offset: int, seed: int) -> None:
    rng = random.Random(seed)
    lines = []
    for atom_idx in range(4):
        resid = residue_offset + atom_idx
        x = 10.0 + atom_idx + rng.random()
        y = 12.0 + atom_idx + rng.random()
        z = 14.0 + atom_idx + rng.random()
        lines.append(
            f"ATOM  {atom_idx + 1:5d}  CA  ALA A{resid:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00           C"
        )
    lines.append("END")
    path.write_text("\n".join(lines))


def _make_export(
    output_dir: Path,
    *,
    split: str,
    protein_id: str,
    residue_offset: int,
    seed: int,
) -> Path:
    pdb_path = output_dir / f"{protein_id}.pdb"
    _write_pdb(pdb_path, residue_offset=residue_offset, seed=seed)

    base = 0.15 + (seed % 5) * 0.03
    attention = torch.tensor(
        [
            0.55 - base / 2.0,
            0.30 + base / 3.0,
            0.15 + base / 6.0,
        ],
        dtype=torch.float32,
    )
    attention = attention / attention.sum()

    pred_label_index = seed % 2
    true_label_index = (seed + 1) % 2

    export = build_protein_export(
        protein_id=protein_id,
        input_mode="dataset",
        split=split,
        pdb_path=str(pdb_path.resolve()),
        residue_numbers=[residue_offset + idx for idx in range(4)],
        valid_node_local_indices=torch.tensor([0, 1, 2, 3]),
        assignment_matrix=torch.tensor(
            [
                [0.85, 0.10, 0.05],
                [0.25, 0.65, 0.10],
                [0.10, 0.20, 0.70],
                [0.75, 0.15, 0.10],
            ],
            dtype=torch.float32,
        ),
        assignment_type="soft",
        attention_weights=attention,
        cluster_mask=torch.tensor([True, True, True]),
        instance_logits=torch.tensor(
            [
                [0.9, 0.2],
                [0.4, 0.8],
                [0.2, 0.5],
            ],
            dtype=torch.float32,
        ),
        instance_probabilities=torch.tensor(
            [
                [0.67, 0.33],
                [0.40, 0.60],
                [0.43, 0.57],
            ],
            dtype=torch.float32,
        ),
        bag_logits=torch.tensor(
            [1.2, 0.4] if pred_label_index == 0 else [0.3, 1.4],
            dtype=torch.float32,
        ),
        bag_probabilities=torch.tensor(
            [0.75, 0.25] if pred_label_index == 0 else [0.22, 0.78],
            dtype=torch.float32,
        ),
        pred_label_index=pred_label_index,
        true_label_index=true_label_index,
        label_decoder={0: "1", 1: "2"},
        checkpoint_path="/tmp/smoke.ckpt",
        config_path="/tmp/smoke_config.yaml",
    )

    json_path = output_dir / f"{protein_id}.json"
    json_path.write_text(json.dumps(export, indent=2))
    return json_path


def _write_split_artifacts(
    root_dir: Path,
    *,
    split: str,
    count: int,
    seed: int,
) -> None:
    split_dir = root_dir / split
    proteins_dir = split_dir / "proteins"
    proteins_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for idx in range(count):
        protein_id = f"{split}_smoke_{idx:03d}"
        json_path = _make_export(
            proteins_dir,
            split=split,
            protein_id=protein_id,
            residue_offset=10 + idx * 5,
            seed=seed + idx,
        )
        rows.append(
            {
                "protein_id": protein_id,
                "split": split,
                "json_path": str(json_path.resolve()),
            }
        )

    index_path = split_dir / "index.csv"
    with open(index_path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["protein_id", "split", "json_path"])
        writer.writeheader()
        writer.writerows(rows)


def prepare_synthetic_exports(
    output_dir: Path,
    *,
    train_count: int,
    val_count: int,
    seed: int,
) -> None:
    _write_split_artifacts(output_dir, split="train", count=train_count, seed=seed)
    _write_split_artifacts(output_dir, split="val", count=val_count, seed=seed + 1000)


def start_http_server(browser_dir: Path, host: str, port: int) -> tuple[ThreadingHTTPServer, threading.Thread]:
    handler = partial(SimpleHTTPRequestHandler, directory=str(browser_dir))
    server = ThreadingHTTPServer((host, port), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def smoke_check_server(base_url: str) -> dict[str, str]:
    checked = {}
    with urlopen(f"{base_url}/index.html") as response:
        html = response.read().decode("utf-8")
        assert "EC ProteinShake Interpretability Browser" in html
        checked["index.html"] = "ok"

    with urlopen(f"{base_url}/manifest.json") as response:
        manifest = json.load(response)
        assert "splits" in manifest
        assert "train" in manifest["splits"]
        checked["manifest.json"] = "ok"

    first_entry = None
    for split in ("train", "val"):
        entries = manifest["splits"].get(split, [])
        if entries:
            first_entry = entries[0]
            break
    if first_entry is None:
        raise AssertionError("Smoke bundle did not contain any browser entries")

    with urlopen(f"{base_url}/{first_entry['pdb_url']}") as response:
        pdb_text = response.read().decode("utf-8")
        assert "ATOM" in pdb_text
        checked["pdb_asset"] = first_entry["pdb_url"]

    return checked


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("EC INTERPRETABILITY BROWSER SMOKE TEST")
    print("=" * 70)
    print(f"Output directory: {output_dir}")

    print("\n[1/4] Creating synthetic per-protein exports...")
    prepare_synthetic_exports(
        output_dir,
        train_count=args.train_count,
        val_count=args.val_count,
        seed=args.sample_seed,
    )
    print(f"  ✓ Train exports: {args.train_count}")
    print(f"  ✓ Validation exports: {args.val_count}")

    print("\n[2/4] Building browser bundle...")
    bundle = build_interpretability_browser_bundle(
        str(output_dir),
        splits=["train", "val"],
        sample_size=args.sample_size,
        sample_seed=args.sample_seed,
    )
    print(f"  ✓ Browser index: {bundle['index_html']}")
    print(f"  ✓ Browser manifest: {bundle['manifest_path']}")
    print(f"  ✓ Sampled counts: {bundle['sampled_counts']}")

    browser_dir = Path(bundle["browser_dir"])
    print("\n[3/4] Starting local HTTP server...")
    server, thread = start_http_server(browser_dir, args.host, args.port)
    host, selected_port = server.server_address[:2]
    base_url = f"http://{host}:{selected_port}"
    print(f"  ✓ Serving browser from {browser_dir}")
    print(f"  ✓ URL: {base_url}/index.html")

    try:
        time.sleep(0.2)
        print("\n[4/4] Probing HTTP endpoints...")
        checked = smoke_check_server(base_url)
        print(f"  ✓ Checked endpoints: {checked}")

        if args.open_browser:
            webbrowser.open(f"{base_url}/index.html")
            print("  ✓ Browser open request submitted")

        if args.check_only:
            print("\nSmoke check complete; shutting down server.")
            return

        print("\nServer is live for manual inspection.")
        print("Press Ctrl+C to stop.")
        while thread.is_alive():
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\nStopping server...")
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
