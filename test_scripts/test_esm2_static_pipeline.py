"""Standalone tests for the static ESM2 cache path."""

from __future__ import annotations

import copy
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
from omegaconf import OmegaConf
from torch_geometric.data import Batch, Data

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from bioblobs.datasets.esm2_cache import (
    prepare_esm2_embedding_cache,
    stitch_windows,
    window_sequence,
)
from bioblobs.datasets.featurizers import ESM2StaticGraphFeaturizer
from bioblobs.modules.encoders.precomputed_encoder import PrecomputedNodeFeatureEncoder
from bioblobs_framework import BioBlobsFramework


def _make_chain_edge_index(num_nodes: int) -> torch.Tensor:
    if num_nodes <= 1:
        return torch.empty((2, 0), dtype=torch.long)

    edges = []
    for idx in range(num_nodes - 1):
        edges.append([idx, idx + 1])
        edges.append([idx + 1, idx])
    return torch.tensor(edges, dtype=torch.long).t().contiguous()


class FakeTokenizer:
    def __call__(self, sequences, return_tensors="pt", padding=True, truncation=False):
        max_len = max(len(seq) for seq in sequences)
        input_ids = torch.zeros((len(sequences), max_len + 2), dtype=torch.long)
        attention_mask = torch.zeros_like(input_ids)

        for row_idx, sequence in enumerate(sequences):
            seq_len = len(sequence)
            input_ids[row_idx, 0] = 0
            if seq_len > 0:
                input_ids[row_idx, 1 : seq_len + 1] = torch.arange(
                    1, seq_len + 1, dtype=torch.long
                )
            input_ids[row_idx, seq_len + 1] = seq_len + 1
            attention_mask[row_idx, : seq_len + 2] = 1

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }


class FakeModel:
    def __init__(self, hidden_size: int = 8):
        self.config = SimpleNamespace(num_hidden_layers=2, hidden_size=hidden_size)
        self.calls = 0

    def eval(self):
        return self

    def to(self, device):
        return self

    def __call__(self, input_ids, attention_mask, output_hidden_states=True):
        self.calls += 1
        batch_size, seq_len = input_ids.shape
        hidden = torch.zeros(
            (batch_size, seq_len, self.config.hidden_size), dtype=torch.float32
        )

        for row_idx in range(batch_size):
            valid_len = int(attention_mask[row_idx].sum().item())
            residue_len = max(valid_len - 2, 0)
            for pos in range(1, residue_len + 1):
                hidden[row_idx, pos, :] = float(pos)

        return SimpleNamespace(hidden_states=(hidden * 0.0, hidden * 0.5, hidden))


def test_precomputed_encoder_noop():
    node_features = torch.randn(6, 640)
    data = Data(node_features=node_features.clone())

    encoder = PrecomputedNodeFeatureEncoder(
        model_name="facebook/esm2_t30_150M_UR50D",
        output_dim=None,
    )
    result = encoder(data)

    assert result is data
    assert torch.equal(result.node_features, node_features)
    assert encoder.get_required_features() == ["node_features"]
    assert encoder.get_output_dim() == 640
    assert encoder.get_num_parameters() == 0
    assert sum(param.numel() for param in encoder.parameters()) == 0


def test_window_stitching_preserves_length_and_averages_overlap():
    sequence = "A" * 1500
    windows = window_sequence(sequence, window_size=1022, window_overlap=128)
    assert windows[0][:2] == (0, 1022)
    assert windows[1][:2] == (894, 1500)

    embeddings = []
    for idx, (start, end, _) in enumerate(windows):
        embeddings.append(torch.full((end - start, 2), float(idx + 1)))

    stitched = stitch_windows(embeddings, windows, len(sequence))
    assert stitched.shape == (1500, 2)
    assert torch.allclose(stitched[100], torch.tensor([1.0, 1.0]))
    assert torch.allclose(stitched[900], torch.tensor([1.5, 1.5]))
    assert torch.allclose(stitched[1300], torch.tensor([2.0, 2.0]))


def test_esm2_static_graph_featurizer_loads_cached_node_features():
    with tempfile.TemporaryDirectory() as tmpdir:
        cache_path = Path(tmpdir) / "protein.pt"
        cached = torch.randn(4, 640, dtype=torch.float16)
        torch.save(cached, cache_path)

        featurizer = ESM2StaticGraphFeaturizer(
            edge_method="knn",
            edge_value=2,
            device="cpu",
        )
        protein = {
            "name": "toy",
            "seq": "ACDX",
            "coords": [
                [[0.0, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, 0.2, 0.0], [0.0, 0.3, 0.0]],
                [[float("inf"), float("inf"), float("inf")]] * 4,
                [[1.0, 0.0, 0.0], [1.0, 0.1, 0.0], [1.0, 0.2, 0.0], [1.0, 0.3, 0.0]],
                [[2.0, 0.0, 0.0], [2.0, 0.1, 0.0], [2.0, 0.2, 0.0], [2.0, 0.3, 0.0]],
            ],
            "resnum": [1, 2, 3, 4],
            "label": 1,
            "partition": torch.tensor([0, -1, 1, 1]),
            "esm2_cache_path": str(cache_path),
        }

        data = featurizer.featurize(protein)

        assert data.node_features.shape == (4, 640)
        assert data.node_features.dtype == torch.float32
        assert data.edge_index.ndim == 2
        assert data.mask.tolist() == [True, False, True, True]
        assert data.num_nodes == 4
        assert torch.equal(data.partition, protein["partition"])
        assert data.y.item() == 1
        assert set(data.edge_index.flatten().tolist()).issubset({0, 2, 3})


def test_prepare_cache_reuses_existing_embeddings():
    from bioblobs.datasets import esm2_cache as esm2_cache_module

    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = OmegaConf.create(
            {
                "datasets": {
                    "data_dir": tmpdir,
                },
                "encoders": {
                    "name": "esm2_static",
                    "model_name": "facebook/esm2_t6_8M_UR50D",
                    "_target_": "bioblobs.modules.encoders.precomputed_encoder.PrecomputedNodeFeatureEncoder",
                    "repr_layer": -1,
                    "output_dim": None,
                    "window_size": 16,
                    "window_overlap": 4,
                    "max_batch_tokens": 32,
                    "cache_dir": "esm2_static_cache",
                    "cache_dtype": "float16",
                    "precompute_missing": True,
                    "overwrite_cache": False,
                    "precompute_device": "cpu",
                },
            }
        )

        structures = [
            {
                "name": "protein_a",
                "seq": "ACDEFGHIKLMNPQRST",
                "coords": [
                    [[float(i), 0.0, 0.0]] * 4 for i in range(17)
                ],
                "resnum": list(range(1, 18)),
                "label": 0,
            }
        ]

        fake_tokenizer = FakeTokenizer()
        fake_model = FakeModel(hidden_size=8)
        original_loader = esm2_cache_module._load_esm2_model_and_tokenizer

        try:
            esm2_cache_module._load_esm2_model_and_tokenizer = (
                lambda model_name, device: (fake_tokenizer, fake_model)
            )

            prepare_esm2_embedding_cache(structures, cfg, "train")
            first_calls = fake_model.calls
            assert first_calls > 0
            assert Path(structures[0]["esm2_cache_path"]).exists()

            second_structures = copy.deepcopy(structures)
            for structure in second_structures:
                structure.pop("esm2_cache_path", None)

            prepare_esm2_embedding_cache(second_structures, cfg, "train")
            assert fake_model.calls == first_calls
            assert second_structures[0]["esm2_cache_path"].endswith("protein_a.pt")
        finally:
            esm2_cache_module._load_esm2_model_and_tokenizer = original_loader


def test_framework_integration_with_precomputed_encoder_and_diffpool():
    cfg = OmegaConf.create(
        {
            "encoders": {
                "name": "esm2_static",
                "_target_": "bioblobs.modules.encoders.precomputed_encoder.PrecomputedNodeFeatureEncoder",
                "model_name": "facebook/esm2_t30_150M_UR50D",
                "output_dim": None,
                "repr_layer": -1,
                "window_size": 1022,
                "window_overlap": 128,
                "max_batch_tokens": 8192,
                "cache_dir": "esm2_static_cache",
                "cache_dtype": "float16",
                "precompute_missing": True,
                "overwrite_cache": False,
                "precompute_device": "cpu",
            },
            "partitioners": {
                "_target_": "bioblobs.modules.partitioners.diffpool.DiffPoolPartitioner",
                "enabled": True,
                "requires_precomputed_partitions": False,
                "pooling": "mean",
                "max_clusters": 4,
                "hidden_dim": 16,
                "temperature": 1.0,
                "entropy_weight": 0.1,
                "link_weight": 1.0,
                "eps": 1.0e-8,
                "emit_interpretability": False,
            },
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

    data_list = [
        Data(
            node_features=torch.randn(5, 640),
            edge_index=_make_chain_edge_index(5),
            mask=torch.tensor([True, True, True, True, True]),
            y=torch.tensor(0),
        ),
        Data(
            node_features=torch.randn(4, 640),
            edge_index=_make_chain_edge_index(4),
            mask=torch.tensor([True, False, True, True]),
            y=torch.tensor(1),
        ),
    ]
    batch = Batch.from_data_list(data_list)

    logits, extra = framework(batch)

    assert logits.shape == (2, 3)
    assert "partitioner_loss" in extra
    assert framework.encoder.get_output_dim() == 640


if __name__ == "__main__":
    test_precomputed_encoder_noop()
    test_window_stitching_preserves_length_and_averages_overlap()
    test_esm2_static_graph_featurizer_loads_cached_node_features()
    test_prepare_cache_reuses_existing_embeddings()
    test_framework_integration_with_precomputed_encoder_and_diffpool()
    print("Static ESM2 pipeline tests passed.")
