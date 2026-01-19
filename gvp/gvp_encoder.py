"""
GVP Encoder Module

Geometric Vector Perceptron (GVP) based protein structure encoder.
Extracted from BioBlobsModel for modularity and reusability.
"""

import torch
import torch.nn as nn
from typing import Tuple, Optional

# Import GVP components from parent module (same as models.py does)
from . import GVP, GVPConvLayer, LayerNorm


class GVP_encoder(nn.Module):
    """
    GVP-based protein structure encoder.
    
    The encoder processes protein graph data with both scalar and vector features,
    performs message passing through GVP convolution layers, and outputs
    scalar node features for downstream tasks.
    
    Args:
        node_in_dim: Input node dimensions (scalar, vector) - tuple of 2 ints.
                     Example: [6, 3] means 6 scalar and 3 vector channels.
        node_h_dim: Hidden node dimensions (scalar, vector) - tuple of 2 ints.
                    Example: [100, 16] means 100 scalar and 16 vector channels.
        edge_in_dim: Input edge dimensions (scalar, vector) - tuple of 2 ints.
                     Example: [32, 1] means 32 scalar and 1 vector channels.
        edge_h_dim: Hidden edge dimensions (scalar, vector) - tuple of 2 ints.
                    Example: [32, 1] means 32 scalar and 1 vector channels.
        num_layers: Number of GVP convolution layers for message passing.
                    Default: 3
        drop_rate: Dropout rate applied in GVP layers.
                   Default: 0.1
        pooling: Pooling strategy name (kept for config compatibility).
                 Note: Pooling logic is NOT implemented in encoder - it stays
                 in BioBlobsModel for flexibility. This parameter is ignored.
                 Default: 'sum'
        seq_in: Whether to use sequence features. If True, an embedding layer
                will be created to embed amino acid sequences (21 tokens -> 20 dims).
                Default: False
    
    Example:
        >>> encoder = GVP_encoder(
        ...     node_in_dim=[6, 3],
        ...     node_h_dim=[100, 16],
        ...     edge_in_dim=[32, 1],
        ...     edge_h_dim=[32, 1],
        ...     num_layers=3,
        ...     drop_rate=0.1,
        ...     seq_in=False
        ... )
        >>> output_dim = encoder.get_output_dim()  # Returns 100
        >>> # Forward pass
        >>> h_V = (torch.randn(50, 6), torch.randn(50, 3, 3))
        >>> h_E = (torch.randn(150, 32), torch.randn(150, 1, 3))
        >>> edge_index = torch.randint(0, 50, (2, 150))
        >>> node_features = encoder(h_V, edge_index, h_E)  # [50, 100]
    """
    
    def __init__(
        self,
        node_in_dim: Tuple[int, int],
        node_h_dim: Tuple[int, int],
        edge_in_dim: Tuple[int, int],
        edge_h_dim: Tuple[int, int],
        num_layers: int = 3,
        drop_rate: float = 0.1,
        pooling: str = 'sum',
        seq_in: bool = False
    ):
        super().__init__()
        
        # Store configuration
        self.node_h_dim = node_h_dim
        self.seq_in = seq_in
        self.num_layers = num_layers
        self.drop_rate = drop_rate
        
        if seq_in:
            # Sequence embedding: 21 amino acid tokens (including unknown) -> 20 dims
            self.sequence_embedding = nn.Embedding(21, 20)
            # Augment scalar node features with sequence embeddings
            node_in_dim = (node_in_dim[0] + 20, node_in_dim[1])
        
        # Node encoder: LayerNorm + GVP
        # Encodes input node features to hidden dimensions
        self.node_encoder = nn.Sequential(
            LayerNorm(node_in_dim),
            GVP(node_in_dim, node_h_dim, activations=(None, None))
        )
        
        # Edge encoder: LayerNorm + GVP
        # Encodes input edge features to hidden dimensions
        self.edge_encoder = nn.Sequential(
            LayerNorm(edge_in_dim),
            GVP(edge_in_dim, edge_h_dim, activations=(None, None))
        )
        
        # GVP convolution layers for message passing
        # Each layer performs graph convolution with geometric vector perceptrons
        self.gvp_layers = nn.ModuleList([
            GVPConvLayer(node_h_dim, edge_h_dim, drop_rate=drop_rate)
            for _ in range(num_layers)
        ])
        
        # Output projection: Extract scalar features only
        # Converts (scalar, vector) tuple to pure scalar features
        ns, _ = node_h_dim
        self.output_projection = nn.Sequential(
            LayerNorm(node_h_dim),
            GVP(node_h_dim, (ns, 0))  # Output: (ns scalar channels, 0 vector channels)
        )
    
    def forward(
        self,
        h_V: Tuple[torch.Tensor, torch.Tensor],
        edge_index: torch.Tensor,
        h_E: Tuple[torch.Tensor, torch.Tensor],
        seq: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Encode protein graph into node features.
        
        Performs the following steps:
        1. Optionally add sequence embeddings to node features
        2. Encode node and edge features
        3. Apply GVP convolution layers for message passing
        4. Project to scalar features only
        
        Args:
            h_V: Node features as tuple (scalar_features, vector_features).
                 - scalar_features: [num_nodes, num_scalar_in] tensor
                 - vector_features: [num_nodes, num_vector_in, 3] tensor
            edge_index: Edge connectivity as [2, num_edges] tensor.
                       First row contains source nodes, second row contains target nodes.
            h_E: Edge features as tuple (scalar_features, vector_features).
                 - scalar_features: [num_edges, num_scalar_edge_in] tensor
                 - vector_features: [num_edges, num_vector_edge_in, 3] tensor
            seq: Optional sequence tensor [num_nodes] with amino acid indices (0-20).
                 Only used if seq_in=True during initialization.
        
        Returns:
            node_features: Scalar node features of shape [num_nodes, node_h_dim[0]].
                          These are the encoded representations ready for downstream tasks
                          (e.g., pooling, clustering, classification).
        
        Example:
            >>> # Single protein with 50 residues
            >>> h_V = (torch.randn(50, 6), torch.randn(50, 3, 3))
            >>> h_E = (torch.randn(150, 32), torch.randn(150, 1, 3))
            >>> edge_index = torch.randint(0, 50, (2, 150))
            >>> node_features = encoder(h_V, edge_index, h_E)
            >>> print(node_features.shape)  # torch.Size([50, 100])
        """
        # Add sequence features if provided and enabled
        if seq is not None and self.seq_in:
            seq_emb = self.sequence_embedding(seq)  # [num_nodes, 20]
            # Concatenate sequence embeddings to scalar node features
            h_V = (torch.cat([h_V[0], seq_emb], dim=-1), h_V[1])
        
        # Encode initial features
        h_V = self.node_encoder(h_V)  # [num_nodes, node_h_dim] tuple
        h_E = self.edge_encoder(h_E)  # [num_edges, edge_h_dim] tuple
        
        # Process through GVP layers (message passing)
        for layer in self.gvp_layers:
            h_V = layer(h_V, edge_index, h_E)
        
        # Extract scalar features only
        node_features = self.output_projection(h_V)  # [num_nodes, ns]
        
        return node_features
    
    def get_output_dim(self) -> int:
        """
        Return the output feature dimension (scalar features only).
        
        This is useful for downstream modules that need to know the
        feature dimension for their input layers (e.g., classifier, partitioner).
        
        Returns:
            int: The number of scalar features in the output (node_h_dim[0]).
        
        Example:
            >>> encoder = GVP_encoder(node_h_dim=[100, 16], ...)
            >>> encoder.get_output_dim()
            100
        """
        return self.node_h_dim[0]
    
    def get_num_parameters(self) -> int:
        """
        Return the total number of trainable parameters in the encoder.
        
        Returns:
            int: Total number of parameters.
        """
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
