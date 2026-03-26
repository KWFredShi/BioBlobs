"""Generate W&B sweep configs for baseline and BioBlobs MIL experiments.

Generates one sweep YAML per (encoder, dataset, split) combination and,
optionally, registers each with W&B.

Usage:
    # Generate configs only:
    python create_sweeps.py baselines
    python create_sweeps.py bioblobs

    # Generate and register with W&B:
    python create_sweeps.py baselines --register --entity <entity>

    # Restrict to a subset:
    python create_sweeps.py baselines --encoders gvp gearnet --datasets ec go
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path

import yaml

# ---------------------------------------------------------------------------
# Experiment matrix
# ---------------------------------------------------------------------------

ENCODERS = ["gvp", "gearnet", "gearnet_edge", "esm2_static", "gvp_esm", "gearnet_esm", "gearnet_edge_esm"]
DATASETS = ["ec", "go", "pfam"]
SPLITS = ["random", "structure"]

# Datasets that need a task override (EC and Pfam default to multi-class)
_DATASET_TASK_OVERRIDE: dict[str, str] = {
    "go": "tasks=multi-label",
}

# W&B metric to optimise per dataset
_DATASET_METRIC: dict[str, str] = {
    "ec": "best_val_acc",
    "go": "best_val_fmax",
    "pfam": "best_val_acc",
}

# ---------------------------------------------------------------------------
# Hyperparameter spaces
# ---------------------------------------------------------------------------

# Shared across all encoders and experiment types
_SHARED_PARAMS: dict[str, object] = {
    "training.epochs": {"value": 40},
    "training.use_cosine_schedule": {"value": True},
    "training.lr": {"distribution": "log_uniform_values", "min": 1e-4, "max": 3e-3},
    "training.weight_decay": {"values": [0.0, 1e-5, 1e-4]},
    "training.warmup_epochs": {"value": 5},
}

# Per-encoder params (batch size, architecture search space)
_ENCODER_PARAMS: dict[str, dict[str, object]] = {
    "gvp": {
        "training.batch_size": {"values": [64, 128]},
        "encoders.num_layers": {"values": [2, 3]},
        "encoders.drop_rate": {"values": [0.0, 0.1, 0.2]},
    },
    "gearnet": {
        "training.batch_size": {"values": [32, 64]},
        "encoders.num_layers": {"values": [5, 6]},
        "encoders.drop_rate": {"values": [0.0, 0.1, 0.2]},
    },
    "gearnet_edge": {
        "training.batch_size": {"values": [8, 16]},
        "encoders.num_layers": {"values": [5, 6]},
        "encoders.drop_rate": {"values": [0.0, 0.1, 0.2]},
    },
    "esm2_static": {
        "training.batch_size": {"values": [64, 128]},
        "encoders.precompute_missing": {"value": False},
        # No num_layers or drop_rate — encoder is frozen/precomputed
    },
    "gvp_esm": {
        "training.batch_size": {"values": [64, 128]},
        "encoders.num_layers": {"values": [2, 3]},
        "encoders.drop_rate": {"values": [0.0, 0.1, 0.2]},
        "encoders.precompute_missing": {"value": False},
    },
    "gearnet_esm": {
        "training.batch_size": {"values": [32, 64]},
        "encoders.num_layers": {"values": [5, 6]},
        "encoders.drop_rate": {"values": [0.0, 0.1, 0.2]},
        "encoders.precompute_missing": {"value": False},
    },
    "gearnet_edge_esm": {
        "training.batch_size": {"values": [8, 16]},
        "encoders.num_layers": {"values": [5, 6]},
        "encoders.drop_rate": {"values": [0.0, 0.1, 0.2]},
        "encoders.precompute_missing": {"value": False},
    },
}

# Decoder + partitioner params per experiment type
_BASELINE_EXTRA_PARAMS: dict[str, object] = {
    "decoders.drop_rate": {"values": [0.0, 0.1, 0.2]},
}

_BIOBLOBS_EXTRA_PARAMS: dict[str, object] = {
    "decoders.dropout": {"values": [0.0, 0.1, 0.2]},
    "partitioners.num_blobs_per_protein": {"values": [3, 5, 8]},
    "partitioners.seed_radius": {"values": [8.0, 10.0, 15.0]},
    "partitioners.proximity_bias": {"values": [0.25, 0.5, 0.75]},
}

# ---------------------------------------------------------------------------
# Config builders
# ---------------------------------------------------------------------------

def _build_command(
    experiment_type: str, encoder: str, dataset: str, split: str,
    ec_level: int | None = None,
) -> list[str]:
    program = (
        "run_bioblobs_sweep.py" if experiment_type == "baselines" else "run_mil_sweep.py"
    )
    config_name = (
        "baseline_example" if experiment_type == "baselines" else "config_mil"
    )

    cmd: list[str] = ["${env}", "${interpreter}", "${program}"]
    cmd += ["--config-name", config_name]

    if experiment_type == "bioblobs":
        cmd += ["--compose-override", "partitioners=bioblobs"]

    cmd += ["--compose-override", f"encoders={encoder}"]

    if dataset != "ec":
        cmd += ["--compose-override", f"datasets={dataset}"]

    if dataset in _DATASET_TASK_OVERRIDE:
        cmd += ["--compose-override", _DATASET_TASK_OVERRIDE[dataset]]

    cmd += ["--compose-override", f"datasets.split={split}"]

    if ec_level is not None and ec_level != 1:
        cmd += ["--compose-override", f"datasets.ec_level={ec_level}"]

    cmd += ["${args_no_hyphens}"]
    return cmd


def _build_parameters(experiment_type: str, encoder: str) -> dict[str, object]:
    params: dict[str, object] = {}
    params.update(_SHARED_PARAMS)
    params.update(_ENCODER_PARAMS[encoder])
    if experiment_type == "baselines":
        params.update(_BASELINE_EXTRA_PARAMS)
    else:
        params.update(_BIOBLOBS_EXTRA_PARAMS)
    return params


def build_sweep_config(
    experiment_type: str, encoder: str, dataset: str, split: str, project: str,
    ec_level: int | None = None,
) -> dict[str, object]:
    program = (
        "run_bioblobs_sweep.py" if experiment_type == "baselines" else "run_mil_sweep.py"
    )
    return {
        "program": program,
        "project": project,
        "method": "bayes",
        "command": _build_command(experiment_type, encoder, dataset, split, ec_level=ec_level),
        "metric": {"name": _DATASET_METRIC[dataset], "goal": "maximize"},
        "early_terminate": {"type": "hyperband", "min_iter": 5, "eta": 2},
        "run_cap": 6 if experiment_type == "baselines" else 12,
        "parameters": _build_parameters(experiment_type, encoder),
    }


def sweep_config_filename(
    experiment_type: str, encoder: str, dataset: str, split: str,
    ec_level: int | None = None,
) -> str:
    prefix = "baseline" if experiment_type == "baselines" else "mil_bioblobs"
    ds = dataset if (ec_level is None or ec_level == 1) else f"{dataset}_l{ec_level}"
    return f"{prefix}_{encoder}_{ds}_{split}.yaml"

# ---------------------------------------------------------------------------
# W&B registration
# ---------------------------------------------------------------------------

def _register_sweep(config_path: Path) -> str | None:
    """Run `wandb sweep <config>` and return the sweep path (entity/project/id)."""
    result = subprocess.run(
        ["wandb", "sweep", str(config_path)],
        capture_output=True,
        text=True,
    )
    output = result.stdout + result.stderr
    match = re.search(r"wandb agent (\S+)", output)
    if match:
        return match.group(1)
    print(f"    [warn] could not parse sweep ID from wandb output:\n{output}")
    return None

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate W&B sweep configs for baseline or BioBlobs experiments."
    )
    parser.add_argument("experiment_type", choices=["baselines", "bioblobs"])
    parser.add_argument(
        "--register",
        action="store_true",
        help="Register each generated sweep with W&B.",
    )
    parser.add_argument(
        "--entity",
        default=None,
        help="W&B entity. Required when using --register.",
    )
    parser.add_argument("--project", default="BioBlobs", help="W&B project name.")
    parser.add_argument("--encoders", nargs="+", default=ENCODERS, choices=ENCODERS)
    parser.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS)
    parser.add_argument("--splits", nargs="+", default=SPLITS, choices=SPLITS)
    parser.add_argument(
        "--ec-level",
        type=int,
        default=None,
        help="EC hierarchy level (1-4). Adds datasets.ec_level override to EC sweeps. "
             "Affects config filenames (e.g. ec_l3) when != 1.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing sweep configs.",
    )
    args = parser.parse_args()

    if args.register and not args.entity:
        parser.error("--entity is required when using --register.")

    sweep_dir = Path("conf/sweeps")
    sweep_dir.mkdir(parents=True, exist_ok=True)

    sweep_ids: dict[str, str] = {}
    n_written = 0

    # ec_level only applies to EC dataset sweeps
    ec_level = args.ec_level

    for encoder in args.encoders:
        for dataset in args.datasets:
            cur_ec_level = ec_level if dataset == "ec" else None
            for split in args.splits:
                filename = sweep_config_filename(args.experiment_type, encoder, dataset, split, ec_level=cur_ec_level)
                out_path = sweep_dir / filename

                if out_path.exists() and not args.overwrite:
                    print(f"  skip (exists): {out_path}")
                    continue

                config = build_sweep_config(
                    args.experiment_type, encoder, dataset, split, args.project, ec_level=cur_ec_level,
                )
                with out_path.open("w") as f:
                    yaml.dump(config, f, default_flow_style=False, sort_keys=False)
                print(f"  wrote: {out_path}")
                n_written += 1

                if args.register:
                    sweep_path = _register_sweep(out_path)
                    key = filename.removesuffix(".yaml")
                    sweep_ids[key] = sweep_path or "unknown"
                    print(f"    registered: {sweep_path}")

    if sweep_ids:
        ids_path = sweep_dir / f"sweep_ids_{args.experiment_type}.json"
        existing: dict[str, str] = {}
        if ids_path.exists():
            existing = json.loads(ids_path.read_text())
        existing.update(sweep_ids)
        ids_path.write_text(json.dumps(existing, indent=2) + "\n")
        print(f"\nSweep IDs saved to: {ids_path}")

    print(f"\nDone. {n_written} config(s) written.")


if __name__ == "__main__":
    main()
