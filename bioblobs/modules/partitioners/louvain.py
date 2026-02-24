"""
Louvain Partitioner

Pre-computed community detection partitioner using Louvain algorithm.
Partitions are computed offline and attached to data objects during dataset loading.
"""

import torch
from torch_scatter import scatter_mean, scatter_max, scatter_sum
from loguru import logger

from .base import BasePartitioner


class LouvainPartitioner(BasePartitioner):
    """
    Partitioner using pre-computed Louvain community detection.
    
    This partitioner expects partition assignments to already exist in batch_data.partition.
    It performs node-to-cluster pooling only:
        - Node features → Cluster features (via partition IDs)
    
    The partition attribute contains LOCAL cluster IDs (0-based per graph).
    This class handles conversion to global cluster IDs for batched processing.
    
    Configuration (conf/partitioners/louvain.yaml):
        _target_: bioblobs.modules.partitioners.louvain.LouvainPartitioner
        pooling: mean  # 'mean', 'max', or 'sum'
    
    Example:
        >>> partitioner = LouvainPartitioner(pooling='mean')
        >>> batch_data = partitioner(batch_data)
        >>> # batch_data.cluster_features.shape = [num_clusters, feature_dim]
        >>> # batch_data.cluster_batch.shape = [num_clusters]
    """
    
    def __init__(self, pooling: str = 'mean', **kwargs):
        """
        Initialize Louvain partitioner.
        
        Args:
            pooling: Aggregation method ('mean', 'max', 'sum')
            **kwargs: Additional arguments (from config, ignored for compatibility)
        """
        super().__init__(pooling=pooling)
        
        # Select scatter function based on pooling type
        if pooling == 'mean':
            self.scatter_fn = scatter_mean
        elif pooling == 'max':
            self.scatter_fn = lambda src, index, dim: scatter_max(src, index, dim)[0]
        elif pooling == 'sum':
            self.scatter_fn = scatter_sum
        else:
            logger.warning(f"Unknown pooling type '{pooling}', defaulting to 'mean'")
            self.scatter_fn = scatter_mean
            self.pooling = 'mean'
        
        logger.info(f"LouvainPartitioner initialized with pooling='{self.pooling}'")
    
    def forward(self, batch_data):
        """
        Pool node features to cluster features via Louvain communities.
        
        Process:
            1. Check if partition attribute exists, fallback to treating each node as cluster
            2. Create global cluster IDs by offsetting local partition IDs
            3. Pool node_features → cluster_features using partition
            4. Store cluster_features and cluster_batch on batch_data
        
        Args:
            batch_data: Batch object with:
                - node_features: [num_nodes, feature_dim]
                - partition: [num_nodes] - Local cluster IDs (optional)
                - batch: [num_nodes] - Graph indices
        
        Returns:
            batch_data: Updated with cluster_features and cluster_batch
        """
        self._validate_inputs(batch_data)
        
        node_features = batch_data.node_features
        batch = batch_data.batch
        
        # Handle missing partition attribute (fallback: each node is its own cluster)
        if not hasattr(batch_data, 'partition') or batch_data.partition is None:
            logger.warning(
                "Missing 'partition' attribute in batch_data. "
                "Falling back to node-level features (each node is a cluster)."
            )
            # Treat each node as its own cluster
            batch_data.cluster_features = node_features
            batch_data.cluster_batch = batch
            return batch_data
        
        partition = batch_data.partition
        
        # --- Stage 1: Create global cluster IDs ---
        # partition contains LOCAL cluster IDs (0-based per graph)
        # We need to offset them to create unique global cluster IDs across the batch
        
        # Compute number of clusters per graph
        num_clusters_per_graph = self._compute_clusters_per_graph(partition, batch)
        
        # Compute cumulative offsets for each graph
        cluster_offsets = torch.cat([
            torch.tensor([0], device=batch.device, dtype=torch.long),
            num_clusters_per_graph.cumsum(dim=0)[:-1]
        ])
        
        # Map each node to its graph's offset
        graph_offsets_per_node = cluster_offsets[batch]
        
        # Create global cluster IDs
        global_cluster_ids = partition + graph_offsets_per_node
        
        # --- Stage 2: Pool nodes to clusters ---
        cluster_features = self.scatter_fn(node_features, global_cluster_ids, dim=0)
        
        # Create batch indices for clusters
        # Each cluster belongs to the graph that its nodes came from
        cluster_batch = self.scatter_fn(
            batch.float().unsqueeze(-1), 
            global_cluster_ids, 
            dim=0
        ).long().squeeze(-1)
        
        # Store results on batch_data
        batch_data.cluster_features = cluster_features
        batch_data.cluster_batch = cluster_batch
        
        return batch_data
    
    def _compute_clusters_per_graph(self, partition, batch):
        """
        Compute number of clusters in each graph.
        
        Args:
            partition: [num_nodes] - Local cluster IDs
            batch: [num_nodes] - Graph indices
        
        Returns:
            num_clusters: [batch_size] - Number of clusters per graph
        """
        batch_size = batch.max().item() + 1
        num_clusters = torch.zeros(batch_size, device=batch.device, dtype=torch.long)
        
        for graph_idx in range(batch_size):
            # Get partition IDs for this graph
            mask = (batch == graph_idx)
            graph_partitions = partition[mask]
            
            # Handle case where partition has -1 (masked out nodes)
            valid_partitions = graph_partitions[graph_partitions >= 0]
            
            if len(valid_partitions) > 0:
                # Number of unique cluster IDs
                num_clusters[graph_idx] = valid_partitions.max().item() + 1
            else:
                # No valid nodes, treat as single cluster
                num_clusters[graph_idx] = 1
        
        return num_clusters
