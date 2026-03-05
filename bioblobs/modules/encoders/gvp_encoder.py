"""
GVP Encoder Module

Geometric Vector Perceptron (GVP) based protein structure encoder.
Full implementation in modules for modularity and reusability.
"""

import torch
import torch.nn as nn
from typing import Tuple, Optional, List

# Import GVP components
from bioblobs.modules.encoders.gvp import GVP, GVPConvLayer, LayerNorm
from .base_encoder import ProteinEncoder


class GVP_encoder(ProteinEncoder):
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
                 in framework for flexibility. This parameter is ignored.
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
        seq_in: bool = False,
        **kwargs,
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
    
    def get_required_features(self) -> List[str]:
        """
        Return list of required attribute names in batch_data.
        
        Returns:
            List[str]: ['node_s', 'node_v', 'edge_index', 'edge_s', 'edge_v', 'batch']
                       If seq_in=True, also includes 'seq'
        """
        features = ['node_s', 'node_v', 'edge_index', 'edge_s', 'edge_v', 'batch']
        if self.seq_in:
            features.append('seq')
        return features
    
    def forward(self, batch_data) -> torch.Tensor:
        """
        Encode protein graph into node features.
        
        Performs the following steps:
        1. Validate required features in batch_data
        2. Extract GVP-specific features (node_s, node_v, edge_s, edge_v, etc.)
        3. Optionally add sequence embeddings to node features
        4. Encode node and edge features
        5. Apply GVP convolution layers for message passing
        6. Project to scalar features only
        7. Add node_features to batch_data
        
        Args:
            batch_data: PyTorch Geometric Batch object with attributes:
                - node_s: [num_nodes, num_scalar_in] scalar node features
                - node_v: [num_nodes, num_vector_in, 3] vector node features
                - edge_index: [2, num_edges] edge connectivity
                - edge_s: [num_edges, num_scalar_edge_in] scalar edge features
                - edge_v: [num_edges, num_vector_edge_in, 3] vector edge features
                - batch: [num_nodes] batch assignment vector
                - seq: (optional) [num_nodes] amino acid indices if seq_in=True
        
        Returns:
            batch_data: Updated batch with node_features attribute added
                       node_features: [num_nodes, node_h_dim[0]] scalar features
        
        Raises:
            AttributeError: If required features are missing from batch_data
        
        Example:
            >>> # Single protein with 50 residues
            >>> batch_data.node_s = torch.randn(50, 6)
            >>> batch_data.node_v = torch.randn(50, 3, 3)
            >>> batch_data.edge_s = torch.randn(150, 32)
            >>> batch_data.edge_v = torch.randn(150, 1, 3)
            >>> batch_data.edge_index = torch.randint(0, 50, (2, 150))
            >>> batch_data.batch = torch.zeros(50, dtype=torch.long)
            >>> batch_data = encoder(batch_data)
            >>> print(batch_data.node_features.shape)  # torch.Size([50, 100])
        """
        # Validate required features
        self._validate_batch_data(batch_data)
        
        # Extract GVP-specific features
        h_V = (batch_data.node_s, batch_data.node_v)
        edge_index = batch_data.edge_index
        h_E = (batch_data.edge_s, batch_data.edge_v)
        seq = getattr(batch_data, 'seq', None) if self.seq_in else None
        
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
        
        # Add to batch_data
        batch_data.node_features = node_features
        
        return batch_data
    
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
