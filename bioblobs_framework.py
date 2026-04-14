"""
Modular BioBlobs Framework

A flexible framework orchestrating protein encoders, partitioners, codebooks, and decoders
for protein structure classification tasks using a pipeline architecture.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf
from hydra.utils import instantiate
from typing import Tuple, List

from bioblobs.modules.encoders.config import resolve_encoder_name, sanitize_encoder_cfg
from bioblobs.modules.pipeline_ops import EncoderOp, PoolingOp, DecoderOp, PartitionerOp, CodebookOp

MIL_DECODER_TARGET = "bioblobs.modules.decoders.mil_decoder.MILDecoder"
INSTANCE_MIL_DECODER_TARGET = "bioblobs.modules.decoders.instance_mil_decoder.InstanceMILDecoder"
MLP_DECODER_TARGET = "bioblobs.modules.decoders.mlp_decoder.MLPDecoder"
DEFAULT_MIL_DECODER_CFG = {
    "_target_": MIL_DECODER_TARGET,
    "dropout": 0.1,
    "return_attention": True,
    "return_instance_predictions": False,
    "num_blobs_per_protein": None,
}
DEFAULT_MLP_DECODER_CFG = {
    "_target_": MLP_DECODER_TARGET,
    "hidden_multipliers": [4, 2],
    "drop_rate": 0.1,
}


class BioBlobsFramework(nn.Module):
    """
    Modular framework orchestrating encoder, partitioner, codebook, and decoder
    using a pipeline architecture.
    
    Components can be swapped via configuration:
    - Encoder: GVP, ESM, GearNet (via Hydra instantiate)
    - Partitioner: Optional (can be disabled)
    - Codebook: Optional (can be disabled)
    - Decoder: MLP or other architectures
    
    Simple pipeline (no partitioner/codebook):
        encoder → pooling → decoder
    When only partitioner is enabled:
        encoder → partitioner → decoder
    When both partitioner and codebook are enabled:
        encoder → partitioner → codebook → decoder
    
    """
    
    def __init__(self, cfg: DictConfig, num_classes: int):
        """
        Initialize framework from Hydra config and build processing pipeline.
        
        Args:
            cfg: Config with keys 'encoders', 'partitioners', 'codebooks', 'decoders'
            num_classes: Number of output classes
        """
        super().__init__()
        
        # Build components using Hydra instantiate
        self.encoder_name = resolve_encoder_name(cfg.encoders)
        self.encoder = instantiate(sanitize_encoder_cfg(cfg.encoders))
        self.partitioner = self._build_partitioner(cfg.partitioners)
        self.codebook = self._build_codebook(cfg.codebooks)
        self.decoder_selection_note = None
        self.decoder = self._build_decoder(cfg.decoders, num_classes)

        # Load pretrained encoder weights if partitioner has a pretrain checkpoint
        self._maybe_load_pretrained_encoder(cfg.partitioners)

        # Store configuration
        self.task_problem_type = cfg.get("tasks", {}).get("problem_type", "multi_class")
        self.pooling = cfg.get('pooling', 'mean')
        self.num_classes = num_classes

        # Build processing pipeline
        self.pipeline = self._build_pipeline()

        # Print pipeline info
        self._print_pipeline_info()
    
    def _maybe_load_pretrained_encoder(self, partitioner_cfg):
        """
        Load pretrained encoder + partitioner (+ optional decoder) weights
        if a pretrain checkpoint is specified.

        Decoder is only loaded if the checkpoint's num_classes matches the
        downstream num_classes; otherwise it's silently skipped.
        """
        ckpt_path = partitioner_cfg.get("pretrain_checkpoint", None)
        if not ckpt_path:
            return
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        if "encoder" in ckpt:
            self.encoder.load_state_dict(ckpt["encoder"], strict=False)
            print(f"  Loaded pretrained encoder from {ckpt_path}")
        if "partitioner" in ckpt and self.partitioner is not None:
            try:
                self.partitioner.load_state_dict(ckpt["partitioner"], strict=False)
                print(f"  Loaded pretrained partitioner from {ckpt_path}")
            except Exception as exc:
                print(f"  Skipped pretrained partitioner load: {exc}")
        if "decoder" in ckpt:
            try:
                self.decoder.load_state_dict(ckpt["decoder"], strict=True)
                print(f"  Loaded pretrained decoder from {ckpt_path}")
            except Exception as exc:
                print(f"  Skipped pretrained decoder load (probably num_classes mismatch): {exc}")

    def _build_partitioner(self, cfg):
        """
        Build partitioner if enabled, else return None.
        
        Args:
            cfg: Partitioner config with 'enabled' flag
            
        Returns:
            Partitioner instance or None
        """
        if cfg.get('enabled', False):
            return instantiate(cfg, input_dim=self.encoder.get_output_dim())
        return None
    
    def _build_codebook(self, cfg):
        """
        Build codebook if enabled, else return None.
        
        Args:
            cfg: Codebook config with 'enabled' flag
            
        Returns:
            Codebook instance or None
        """
        if cfg.get('enabled', False):
            return instantiate(cfg)
        return None
    
    def _build_decoder(self, cfg, num_classes):
        """
        Build decoder with auto-wired dimensions.
        
        Args:
            cfg: Decoder config
            num_classes: Number of output classes
            
        Returns:
            Decoder instance
        """
        input_dim = self.encoder.get_output_dim()
        decoder_cfg = self._resolve_decoder_cfg(cfg)
        return instantiate(decoder_cfg, input_dim=input_dim, num_classes=num_classes)

    def _resolve_decoder_cfg(self, cfg):
        """
        Resolve decoder configuration based on the active pipeline.

        Decoder family is determined by whether the partitioner is enabled:
        partitioner on -> MIL (or instance MIL), partitioner off -> MLP.
        If the user explicitly selects instance_mil, respect that choice.
        """
        if self.partitioner is not None:
            if self._decoder_cfg_is_mil(cfg) or self._decoder_cfg_is_instance_mil(cfg):
                return cfg
            self.decoder_selection_note = (
                "Partitioner enabled; overriding decoder selection to MILDecoder."
            )
            return OmegaConf.create(DEFAULT_MIL_DECODER_CFG)

        if self._decoder_cfg_is_mlp(cfg):
            return cfg

        self.decoder_selection_note = (
            "Partitioner disabled; overriding decoder selection to MLPDecoder."
        )
        return OmegaConf.create(DEFAULT_MLP_DECODER_CFG)

    def _decoder_cfg_is_mil(self, cfg) -> bool:
        """Check whether the decoder config targets the MIL decoder."""
        return cfg.get("_target_", "") == MIL_DECODER_TARGET

    def _decoder_cfg_is_instance_mil(self, cfg) -> bool:
        """Check whether the decoder config targets the instance-level MIL decoder."""
        return cfg.get("_target_", "") == INSTANCE_MIL_DECODER_TARGET

    def _decoder_cfg_is_mlp(self, cfg) -> bool:
        """Check whether the decoder config targets the baseline MLP decoder."""
        return cfg.get("_target_", "") == MLP_DECODER_TARGET
    
    def _build_pipeline(self) -> List:
        """
        Build processing pipeline based on enabled components.
        
        Returns:
            List of callable pipeline operations
        """
        pipeline = []
        
        # 1. Encoder (always present)
        pipeline.append(EncoderOp(self.encoder))
        
        # 2. Branch based on partitioner and decoder type
        if self.partitioner is not None:
            # Partitioner is enabled
            pipeline.append(PartitionerOp(self.partitioner))
            
            # Check if decoder is MIL-based
            if self._is_mil_decoder():
                # MIL path: partitioner → MIL decoder
                # MIL decoder handles pooling internally
                # Codebook not supported with MIL (for now)
                if self.codebook is not None:
                    raise ValueError(
                        "Codebook not yet supported with MIL decoder. "
                        "Set codebooks.enabled=false when using MIL."
                    )
                # No explicit pooling step - MIL decoder handles it
            else:
                # Standard path: partitioner → [codebook] → pooling → decoder
                if self.codebook is not None:
                    pipeline.append(CodebookOp(self.codebook))
                
                # Pool blob features to graph features
                pipeline.append(PoolingOp(self.pooling))
        else:
            # No partitioner: simple pooling → decoder
            if self._is_mil_decoder():
                raise ValueError(
                    "MIL decoder requires an enabled partitioner. "
                    "Set partitioners.enabled=true or use the MLP decoder."
                )
            pipeline.append(PoolingOp(self.pooling))
        
        # 3. Decoder (always present)
        pipeline.append(DecoderOp(self.decoder))
        
        return pipeline
    
    def _is_mil_decoder(self) -> bool:
        """Check if decoder is MIL-based (embedding-level or instance-level)."""
        from bioblobs.modules.decoders.mil_decoder import MILDecoder
        from bioblobs.modules.decoders.instance_mil_decoder import InstanceMILDecoder
        return isinstance(self.decoder, (MILDecoder, InstanceMILDecoder))

    def _is_instance_mil_decoder(self) -> bool:
        """Check if decoder is instance-level MIL."""
        from bioblobs.modules.decoders.instance_mil_decoder import InstanceMILDecoder
        return isinstance(self.decoder, InstanceMILDecoder)
    
    def _print_pipeline_info(self):
        """Print pipeline configuration for debugging."""
        print("\n" + "="*70)
        print("BioBlobs Framework Pipeline")
        print("="*70)
        print(f"Encoder: {type(self.encoder).__name__}")
        print(f"  - Output dim: {self.encoder.get_output_dim()}")
        print(f"  - Required features: {self.encoder.get_required_features()}")
        
        if self.partitioner is not None:
            print(f"Partitioner: {type(self.partitioner).__name__} (enabled)")
        else:
            print("Partitioner: Disabled")
        
        if self.codebook is not None:
            print(f"Codebook: {type(self.codebook).__name__} (enabled)")
        else:
            print("Codebook: Disabled")
        
        # Check if MIL decoder
        if self._is_instance_mil_decoder():
            print("Decoder: Instance-Level MIL")
            print(f"  - Per-blob classify → Gumbel-Softmax → max class number")
        elif self._is_mil_decoder():
            print("Decoder: MIL (Multiple Instance Learning)")
            print(f"  - Combines attention-based pooling + classification")
        else:
            print(f"  - Using pooling: {self.pooling}")
            print(f"Decoder: {type(self.decoder).__name__}")
        if self.decoder_selection_note is not None:
            print(f"  - {self.decoder_selection_note}")
        
        print(f"  - Num classes: {self.num_classes}")
        
        print(f"\nPipeline ({len(self.pipeline)} operations):")
        for i, op in enumerate(self.pipeline, 1):
            print(f"  {i}. {type(op).__name__}")
        print("="*70 + "\n")
    
    def forward(self, batch_data):
        """
        Forward pass through the pipeline.
        
        Args:
            batch_data: PyTorch Geometric Batch object with required features
                       (depends on encoder type - see encoder.get_required_features())
            
        Returns:
            logits: Classification logits [batch_size, num_classes]
            extra: Dict with auxiliary outputs
        
        Example:
            >>> # For GVP encoder
            >>> batch_data.node_s = torch.randn(100, 6)
            >>> batch_data.node_v = torch.randn(100, 3, 3)
            >>> batch_data.edge_s = torch.randn(300, 32)
            >>> batch_data.edge_v = torch.randn(300, 1, 3)
            >>> batch_data.edge_index = torch.randint(0, 100, (2, 300))
            >>> batch_data.batch = torch.zeros(100, dtype=torch.long)
            >>> logits, extra = framework(batch_data)
        """
        # Initialize extra dict for auxiliary outputs
        extra = {}
        
        # Execute pipeline
        result = batch_data
        for operation in self.pipeline:
            result, extra = operation(result, extra)
        
        # result is now logits after decoder
        logits = result
        
        return logits, extra
    
    def compute_cross_entropy_loss(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Compute classification loss.
        
        Args:
            logits: Classification logits [batch_size, num_classes]
            labels: Ground truth labels [batch_size]
            
        Returns:
            loss: Cross-entropy loss
        """
        return F.cross_entropy(logits, labels)
    
    def predict_with_proba(self, batch_data) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get class predictions and probabilities.

        Args:
            batch_data: PyTorch Geometric Batch object

        Returns:
            predictions: Predicted class indices [batch_size]
            probabilities: Class probabilities [batch_size, num_classes]
        """
        with torch.no_grad():
            logits, _ = self.forward(batch_data)
            if self.task_problem_type == "multi_label":
                probabilities = torch.sigmoid(logits)
                predictions = probabilities >= 0.5
            else:
                probabilities = torch.softmax(logits, dim=-1)
                predictions = torch.argmax(logits, dim=-1)
            return predictions, probabilities
    

    

# Backward compatibility alias
BioBlobsModel = BioBlobsFramework
