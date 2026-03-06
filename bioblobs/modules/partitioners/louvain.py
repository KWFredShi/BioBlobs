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
    
    def __init__(
        self,
        pooling: str = 'mean',
        emit_interpretability: bool = False,
        **kwargs,
    ):
        """
        Initialize Louvain partitioner.
        
        Args:
            pooling: Aggregation method ('mean', 'max', 'sum')
            emit_interpretability: Emit standardized assignment provenance for
                post-hoc interpretability consumers.
            **kwargs: Additional arguments (from config, ignored for compatibility)
        """
        super().__init__(
            pooling=pooling, emit_interpretability=emit_interpretability
        )
        
        if pooling not in {'mean', 'max', 'sum'}:
            logger.warning(f"Unknown pooling type '{pooling}', defaulting to 'mean'")
            self.pooling = 'mean'
        
        logger.info(f"LouvainPartitioner initialized with pooling='{self.pooling}'")

    def _pool(self, src, index, dim=0, dim_size=None):
        """Pool values by index with configured aggregation."""
        if self.pooling == 'mean':
            return scatter_mean(src, index, dim=dim, dim_size=dim_size)
        if self.pooling == 'max':
            pooled = scatter_max(src, index, dim=dim, dim_size=dim_size)[0]
            if pooled.is_floating_point():
                pooled = torch.nan_to_num(pooled, nan=0.0, posinf=0.0, neginf=0.0)
            return pooled
        return scatter_sum(src, index, dim=dim, dim_size=dim_size)
    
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
        self._clear_interpretability_payload(batch_data)
        
        node_features = batch_data.node_features
        batch = batch_data.batch
        batch_size = int(batch.max().item()) + 1
        
        # Handle missing partition attribute (fallback: each node is its own cluster)
        if not hasattr(batch_data, 'partition') or batch_data.partition is None:
            logger.warning(
                "Missing 'partition' attribute in batch_data. "
                "Falling back to node-level features (each node is a cluster)."
            )
            # Treat each node as its own cluster
            batch_data.cluster_features = node_features
            batch_data.cluster_batch = batch
            if self.emit_interpretability:
                num_clusters_per_graph = torch.bincount(batch, minlength=batch_size)
                self._set_interpretability_payload(
                    batch_data=batch_data,
                    assignment_type="hard",
                    num_clusters_per_graph=num_clusters_per_graph,
                    valid_node_local_indices_per_graph=(
                        self._fallback_valid_node_local_indices(batch, batch_size)
                    ),
                    assignment_matrices_per_graph=(
                        self._fallback_assignment_matrices(batch, batch_size, node_features)
                    ),
                )
            return batch_data
        
        partition = batch_data.partition
        
        # Keep only valid nodes for cluster pooling (partition >= 0).
        # Nodes with -1 are masked out during offline partition generation.
        valid_mask = partition >= 0
        if not valid_mask.any():
            logger.warning(
                "All partition assignments are -1 in current batch. "
                "Falling back to node-level features (each node is a cluster)."
            )
            batch_data.cluster_features = node_features
            batch_data.cluster_batch = batch
            if self.emit_interpretability:
                num_clusters_per_graph = torch.bincount(batch, minlength=batch_size)
                self._set_interpretability_payload(
                    batch_data=batch_data,
                    assignment_type="hard",
                    num_clusters_per_graph=num_clusters_per_graph,
                    valid_node_local_indices_per_graph=(
                        self._fallback_valid_node_local_indices(batch, batch_size)
                    ),
                    assignment_matrices_per_graph=(
                        self._fallback_assignment_matrices(batch, batch_size, node_features)
                    ),
                )
            return batch_data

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
        
        # Map each VALID node to its graph offset and create global cluster IDs
        graph_offsets_per_node = cluster_offsets[batch]
        global_cluster_ids = partition[valid_mask] + graph_offsets_per_node[valid_mask]

        # --- Stage 2: Pool valid nodes to clusters ---
        num_total_clusters = int(num_clusters_per_graph.sum().item())
        cluster_features = self._pool(
            node_features[valid_mask],
            global_cluster_ids,
            dim=0,
            dim_size=num_total_clusters,
        )
        if cluster_features.is_floating_point():
            cluster_features = torch.nan_to_num(
                cluster_features, nan=0.0, posinf=0.0, neginf=0.0
            )

        # Build cluster -> graph mapping directly from per-graph cluster counts.
        cluster_batch = torch.arange(
            batch_size, device=batch.device, dtype=torch.long
        ).repeat_interleave(num_clusters_per_graph)

        # Store results on batch_data
        batch_data.cluster_features = cluster_features
        batch_data.cluster_batch = cluster_batch
        if self.emit_interpretability:
            self._set_interpretability_payload(
                batch_data=batch_data,
                assignment_type="hard",
                num_clusters_per_graph=num_clusters_per_graph,
                valid_node_local_indices_per_graph=(
                    self._valid_node_local_indices_per_graph(partition, batch, batch_size)
                ),
                assignment_matrices_per_graph=(
                    self._assignment_matrices_per_graph(
                        partition, batch, batch_size, num_clusters_per_graph, node_features
                    )
                ),
            )
        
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

    def _valid_node_local_indices_per_graph(self, partition, batch, batch_size):
        """Return per-graph local node indices for valid Louvain assignments."""
        valid_node_local_indices = []
        for graph_idx in range(batch_size):
            graph_mask = batch == graph_idx
            graph_positions = torch.arange(
                int(graph_mask.sum().item()),
                device=batch.device,
                dtype=torch.long,
            )
            graph_partitions = partition[graph_mask]
            valid_node_local_indices.append(graph_positions[graph_partitions >= 0])
        return valid_node_local_indices

    def _assignment_matrices_per_graph(
        self, partition, batch, batch_size, num_clusters_per_graph, node_features
    ):
        """Build one-hot node-to-cluster assignments for each graph."""
        assignment_matrices = []
        dtype = node_features.dtype if node_features.is_floating_point() else torch.float32

        for graph_idx in range(batch_size):
            graph_mask = batch == graph_idx
            graph_partitions = partition[graph_mask]
            valid_partitions = graph_partitions[graph_partitions >= 0]
            num_clusters = int(num_clusters_per_graph[graph_idx].item())

            if valid_partitions.numel() == 0:
                assignment_matrices.append(
                    torch.zeros(
                        (0, num_clusters),
                        device=batch.device,
                        dtype=dtype,
                    )
                )
                continue

            assignment = torch.zeros(
                (valid_partitions.numel(), num_clusters),
                device=batch.device,
                dtype=dtype,
            )
            assignment[
                torch.arange(valid_partitions.numel(), device=batch.device),
                valid_partitions.long(),
            ] = 1.0
            assignment_matrices.append(assignment)

        return assignment_matrices

    def _fallback_valid_node_local_indices(self, batch, batch_size):
        """Return all node positions when falling back to node-level clusters."""
        return [
            torch.arange(
                int((batch == graph_idx).sum().item()),
                device=batch.device,
                dtype=torch.long,
            )
            for graph_idx in range(batch_size)
        ]

    def _fallback_assignment_matrices(self, batch, batch_size, node_features):
        """Build identity assignments when every node is its own cluster."""
        dtype = node_features.dtype if node_features.is_floating_point() else torch.float32
        return [
            torch.eye(
                int((batch == graph_idx).sum().item()),
                device=batch.device,
                dtype=dtype,
            )
            for graph_idx in range(batch_size)
        ]
