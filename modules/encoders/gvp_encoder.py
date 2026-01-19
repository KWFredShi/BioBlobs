"""Wrapper for existing GVP encoder implementation."""
from gvp.gvp_encoder import GVP_encoder as _GVP_encoder
from .base_encoder import ProteinEncoder


class GVP_encoder(_GVP_encoder, ProteinEncoder):
    """GVP encoder compatible with modular framework."""
    pass  # Inherits all functionality from gvp.gvp_encoder.GVP_encoder
