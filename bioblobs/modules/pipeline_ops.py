"""
Pipeline Operations

Callable wrappers for framework components that can be chained together
in a processing pipeline.
"""

import torch
import torch.nn as nn
from torch_scatter import scatter_mean, scatter_sum, scatter_max


class EncoderOp:
    """Wraps encoder in a callable pipeline operation."""
    
    def __init__(self, encoder):
        """
        Args:
            encoder: ProteinEncoder instance
        """
        self.encoder = encoder
    
    def __call__(self, batch_data, extra):
        """
        Execute encoder operation.
        
        Args:
            batch_data: Batch object
            extra: Dict for auxiliary outputs
            
        Returns:
            batch_data: Updated with node_features
            extra: Unchanged
        """
        batch_data = self.encoder(batch_data)
        return batch_data, extra


class PoolingOp:
    """Pools node features to graph level."""
    
    def __init__(self, pooling_type='mean'):
        """
        Args:
            pooling_type: 'mean', 'max', or 'sum'
        """
        self.pooling_type = pooling_type
    
    def __call__(self, batch_data, extra):
        """
        Execute pooling operation.
        
        Args:
            batch_data: Batch object with node_features and batch attributes
            extra: Dict for auxiliary outputs
            
        Returns:
            batch_data: Updated with graph_features
            extra: Unchanged
        """
        node_features = batch_data.node_features
        batch = batch_data.batch
        
        if self.pooling_type == "mean":
            graph_features = scatter_mean(node_features, batch, dim=0)
        elif self.pooling_type == "max":
            graph_features = scatter_max(node_features, batch, dim=0)[0]
        elif self.pooling_type == "sum":
            graph_features = scatter_sum(node_features, batch, dim=0)
        else:
            graph_features = scatter_mean(node_features, batch, dim=0)
        
        batch_data.graph_features = graph_features
        return batch_data, extra


class DecoderOp:
    """Wraps decoder in a callable pipeline operation."""
    
    def __init__(self, decoder):
        """
        Args:
            decoder: BaseDecoder instance
        """
        self.decoder = decoder
    
    def __call__(self, batch_data, extra):
        """
        Execute decoder operation.
        
        Args:
            batch_data: Batch object with graph_features attribute
            extra: Dict for auxiliary outputs
            
        Returns:
            logits: Classification logits [batch_size, num_classes]
            extra: Unchanged
        """
        graph_features = batch_data.graph_features
        logits = self.decoder(graph_features)
        return logits, extra


class PartitionerOp:
    """Wraps partitioner in a callable pipeline operation."""
    
    def __init__(self, partitioner):
        """
        Args:
            partitioner: Partitioner instance
        """
        self.partitioner = partitioner
    
    def __call__(self, batch_data, extra):
        """
        Execute partitioner operation.
        
        Args:
            batch_data: Batch object with node_features attribute
            extra: Dict for auxiliary outputs
            
        Returns:
            batch_data: Updated with partition information
            extra: Updated with partitions list
        """
        # Extract protein names from batch (list of strings, one per graph)
        if not hasattr(batch_data, 'name'):
            raise AttributeError("batch_data must have 'name' attribute for partition lookup")
        
        protein_names = batch_data.name
        
        # Retrieve partitions for each protein in batch
        batch_partitions = []
        for name in protein_names:
            partition = self.partitioner.get_partition(name)
            batch_partitions.append(partition)
        
        # Store partitions in extra dict for downstream use
        extra['partitions'] = batch_partitions
        
        # For initial implementation, just verify partitions are accessible
        # TODO: Create assignment matrix or cluster features from partitions
        
        return batch_data, extra


class CodebookOp:
    """Wraps codebook in a callable pipeline operation."""
    
    def __init__(self, codebook):
        """
        Args:
            codebook: VQCodebook instance
        """
        self.codebook = codebook
    
    def __call__(self, batch_data, extra):
        """
        Execute codebook operation.
        
        Args:
            batch_data: Batch object with cluster_features attribute
            extra: Dict for auxiliary outputs
            
        Returns:
            batch_data: Updated with quantized cluster_features
            extra: Updated with vq_loss, code_indices, etc.
        """
        # TODO: Implement when codebook is used
        # This is a stub for future implementation
        raise NotImplementedError("CodebookOp not yet implemented")
