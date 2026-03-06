"""Tests for the encoder config contract based on cfg.encoders.name."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from bioblobs.modules.encoders.config import resolve_encoder_name, sanitize_encoder_cfg
from bioblobs_framework import BioBlobsFramework


def test_resolve_encoder_name_requires_name():
    enc_cfg = OmegaConf.create(
        {
            "_target_": "bioblobs.modules.encoders.gvp_encoder.GVP_encoder",
        }
    )

    with pytest.raises(ValueError, match="Missing cfg.encoders.name"):
        resolve_encoder_name(enc_cfg)


def test_resolve_encoder_name_rejects_unsupported_name():
    enc_cfg = OmegaConf.create(
        {
            "name": "unknown",
            "_target_": "bioblobs.modules.encoders.gvp_encoder.GVP_encoder",
        }
    )

    with pytest.raises(ValueError, match="Unsupported cfg.encoders.name"):
        resolve_encoder_name(enc_cfg)


def test_resolve_encoder_name_rejects_target_mismatch():
    enc_cfg = OmegaConf.create(
        {
            "name": "gvp",
            "_target_": "bioblobs.modules.encoders.gearnet_encoder.GearNetEncoder",
        }
    )

    with pytest.raises(ValueError, match="Encoder config mismatch"):
        resolve_encoder_name(enc_cfg)


def test_sanitize_encoder_cfg_removes_name():
    enc_cfg = OmegaConf.create(
        {
            "name": "gvp",
            "_target_": "bioblobs.modules.encoders.gvp_encoder.GVP_encoder",
            "node_in_dim": [6, 3],
        }
    )

    clean_cfg = sanitize_encoder_cfg(enc_cfg)
    assert "name" not in clean_cfg
    assert clean_cfg._target_ == enc_cfg._target_
    assert clean_cfg.node_in_dim == enc_cfg.node_in_dim


def test_framework_instantiation_accepts_encoder_name_metadata():
    cfg = OmegaConf.create(
        {
            "encoders": {
                "name": "gvp",
                "_target_": "bioblobs.modules.encoders.gvp_encoder.GVP_encoder",
                "node_in_dim": [6, 3],
                "node_h_dim": [32, 8],
                "edge_in_dim": [32, 1],
                "edge_h_dim": [16, 1],
                "num_layers": 1,
                "drop_rate": 0.1,
                "pooling": "sum",
                "seq_in": False,
                "num_rbf": 16,
                "num_positional_embeddings": 16,
            },
            "partitioners": {"enabled": False},
            "codebooks": {"enabled": False},
            "decoders": {
                "_target_": "bioblobs.modules.decoders.mlp_decoder.MLPDecoder",
                "hidden_multipliers": [2],
                "drop_rate": 0.1,
            },
            "pooling": "mean",
        }
    )

    framework = BioBlobsFramework(cfg, num_classes=3)

    assert framework.encoder_name == "gvp"
    assert framework.encoder.__class__.__name__ == "GVP_encoder"
