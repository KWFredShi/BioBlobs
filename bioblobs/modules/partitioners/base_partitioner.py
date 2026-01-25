"""
Base Partitioner Module

Abstract base class for graph partitioning algorithms.
"""

from abc import ABC, abstractmethod
import torch.nn as nn


class BasePartitioner(ABC, nn.Module):
    """
    Base class for protein graph partitioners.
    
    Partitioners divide protein graphs into subgraphs/clusters using
    various algorithms (e.g., Louvain, hierarchical clustering).
    """
    
    @abstractmethod
    def load_partitions(self, dataset, cache_dir):
        """
        Load partitions from cache or compute them if cache doesn't exist.
        
        Args:
            dataset: PyTorch Geometric dataset containing protein graphs
            cache_dir: Directory path for caching partitions
            
        Returns:
            None (stores partitions internally in self.partitions)
        """
        pass
    
    @abstractmethod
    def get_partition(self, protein_name):
        """
        Get partition for a specific protein.
        
        Args:
            protein_name: Name/ID of the protein
            
        Returns:
            List of cluster IDs per node (e.g., [0, 0, 1, 1, 0])
        """
        pass
    
    def forward(self, batch_data, extra):
        """
        Apply partitions to batch data.
        
        Args:
            batch_data: PyTorch Geometric Batch object
            extra: Dict for auxiliary outputs
            
        Returns:
            batch_data: Updated batch data
            extra: Updated extra dict with partition information
        """
        # Default implementation - can be overridden by subclasses
        # Extract protein names from batch
        if hasattr(batch_data, 'name'):
            protein_names = batch_data.name
            
            # Retrieve partitions for each protein in batch
            batch_partitions = []
            for name in protein_names:
                partition = self.get_partition(name)
                batch_partitions.append(partition)
            
            # Store in extra dict
            extra['partitions'] = batch_partitions
        
        return batch_data, extra
