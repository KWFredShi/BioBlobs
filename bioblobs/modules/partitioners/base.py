"""
Base Partitioner Interface

Defines the abstract interface for all partitioner modules in BioBlobs framework.
Partitioners transform node-level features into cluster-level features.
"""

import torch.nn as nn
from abc import ABC, abstractmethod
from typing import List, Optional, Sequence


class BasePartitioner(nn.Module, ABC):
    """
    Abstract base class for partitioner modules.
    
    Partitioners process batched protein graphs and aggregate node features
    into cluster-level features. Graph-level pooling is handled separately.
    
    Expected Input (batch_data attributes):
        - node_features: [num_nodes, feature_dim] - Node embeddings from encoder
        - batch: [num_nodes] - Graph assignment for each node
        - (optional) edge_index: [2, num_edges] - Graph connectivity for learned
          graph-aware partitioners such as DiffPool
        - (optional) partition: [num_nodes] - Local cluster IDs for hard /
          precomputed partitioners such as Louvain
        - (optional) mask: [num_nodes] - Valid node mask
    
    Expected Output (updated batch_data attributes):
        - cluster_features: [num_clusters, feature_dim] - Cluster-level representations
        - cluster_batch: [num_clusters] - Graph assignment for each cluster
    
    Pipeline Flow:
        node_features → cluster pooling → cluster_features
        (Graph pooling is handled by PoolingOp in the pipeline)
    """
    
    def __init__(self, pooling: str = 'mean'):
        """
        Initialize base partitioner.
        
        Args:
            pooling: Pooling method for aggregation ('mean', 'max', 'sum')
        """
        super().__init__()
        self.pooling = pooling
    
    @abstractmethod
    def forward(self, batch_data):
        """
        Transform node features to cluster features via partitioning.
        
        Args:
            batch_data: PyTorch Geometric Batch object with:
                - node_features: [num_nodes, feature_dim]
                - partition: [num_nodes] - Local cluster IDs
                - batch: [num_nodes] - Graph indices
        
        Returns:
            batch_data: Updated with cluster_features and cluster_batch attributes
        
        Raises:
            NotImplementedError: Must be implemented by subclass
        """
        raise NotImplementedError("Subclasses must implement forward()")
    
    def get_pooling_type(self) -> str:
        """
        Get the pooling method used by this partitioner.
        
        Returns:
            str: Pooling type ('mean', 'max', 'sum')
        """
        return self.pooling

    def get_required_features(self) -> List[str]:
        """
        Get the batch_data features required by this partitioner.

        Returns:
            List[str]: Required batch_data attribute names
        """
        return ['node_features', 'batch']
    
    def _validate_inputs(
        self, batch_data, required: Optional[Sequence[str]] = None
    ):
        """
        Validate that batch_data has required attributes.
        
        Args:
            batch_data: Batch object to validate
            required: Optional explicit list of required attributes. Defaults to
                self.get_required_features().
        
        Raises:
            AttributeError: If required attributes are missing
        """
        required = list(required or self.get_required_features())
        for attr in required:
            if not hasattr(batch_data, attr):
                raise AttributeError(
                    f"batch_data missing required attribute '{attr}' for partitioner"
                )
