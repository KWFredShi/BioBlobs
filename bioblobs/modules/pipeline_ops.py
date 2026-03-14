"""
Pipeline Operations

Callable wrappers for framework components that can be chained together
in a processing pipeline.
"""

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
    """Pools node/cluster features to graph level."""
    
    def __init__(self, pooling_type='mean'):
        """
        Args:
            pooling_type: 'mean', 'max', or 'sum'
        """
        self.pooling_type = pooling_type
    
    def __call__(self, batch_data, extra):
        """
        Execute pooling operation.
        
        Handles two cases:
        1. If cluster_features exists: integrate with node_features then pool to graph
        2. Otherwise: pool node_features directly to graph
        
        Args:
            batch_data: Batch object with:
                - node_features and batch (always present)
                - cluster_features and cluster_batch (optional, from partitioner)
            extra: Dict for auxiliary outputs
            
        Returns:
            batch_data: Updated with graph_features
            extra: Unchanged
        """
        # Check if cluster features are present (from partitioner)
        if hasattr(batch_data, 'cluster_features') and batch_data.cluster_features is not None:
            # TODO: Implement integration of node_features and cluster_features
            # Placeholder: Currently just pool cluster_features to graph_features
            # Future options:
            #   - Concatenate node_features and cluster_features
            #   - Attention-weighted fusion
            #   - Hierarchical pooling
            #   - Separate pooling then concatenate
            cluster_features = batch_data.cluster_features
            cluster_batch = batch_data.cluster_batch
            cluster_presence = getattr(batch_data, 'cluster_presence', None)
            presence_threshold = getattr(
                batch_data, 'cluster_presence_threshold', 0.5
            )

            if cluster_presence is None:
                if self.pooling_type == "mean":
                    graph_features = scatter_mean(cluster_features, cluster_batch, dim=0)
                elif self.pooling_type == "max":
                    graph_features = scatter_max(cluster_features, cluster_batch, dim=0)[0]
                elif self.pooling_type == "sum":
                    graph_features = scatter_sum(cluster_features, cluster_batch, dim=0)
                else:
                    graph_features = scatter_mean(cluster_features, cluster_batch, dim=0)
            else:
                weights = cluster_presence.to(cluster_features.dtype).clamp_min(0.0)
                weighted_features = cluster_features * weights.unsqueeze(-1)
                if self.pooling_type == "mean":
                    numer = scatter_sum(weighted_features, cluster_batch, dim=0)
                    denom = scatter_sum(weights, cluster_batch, dim=0).clamp_min(1e-8)
                    graph_features = numer / denom.unsqueeze(-1)
                elif self.pooling_type == "max":
                    active_mask = weights > float(presence_threshold)
                    masked = cluster_features.clone()
                    if masked.is_floating_point():
                        masked[~active_mask] = float("-inf")
                    pooled = scatter_max(masked, cluster_batch, dim=0)[0]
                    if pooled.is_floating_point():
                        pooled = pooled.nan_to_num(
                            nan=0.0, posinf=0.0, neginf=0.0
                        )
                    graph_features = pooled
                elif self.pooling_type == "sum":
                    graph_features = scatter_sum(weighted_features, cluster_batch, dim=0)
                else:
                    numer = scatter_sum(weighted_features, cluster_batch, dim=0)
                    denom = scatter_sum(weights, cluster_batch, dim=0).clamp_min(1e-8)
                    graph_features = numer / denom.unsqueeze(-1)
        else:
            # Standard node-level pooling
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
            decoder: BaseDecoder instance (or MILDecoder)
        """
        self.decoder = decoder
        self.is_mil = self._check_if_mil(decoder)
    
    def __call__(self, batch_data, extra):
        """
        Execute decoder operation.
        
        Args:
            batch_data: Batch object with graph_features (standard)
                       OR cluster_features + cluster_batch (MIL decoder)
            extra: Dict for auxiliary outputs
            
        Returns:
            logits: Classification logits [batch_size, num_classes]
            extra: Updated with MIL-specific outputs if applicable
        """
        if self.is_mil:
            # MIL decoder handles cluster features directly
            # It expects batch_data.cluster_features and batch_data.cluster_batch
            logits, mil_extra = self.decoder(batch_data)
            extra.update(mil_extra)
        else:
            # Standard decoder expects pooled graph features
            graph_features = batch_data.graph_features
            logits = self.decoder(graph_features)
        
        return logits, extra
    
    def _check_if_mil(self, decoder):
        """Check if decoder is MIL-based."""
        from bioblobs.modules.decoders.mil_decoder import MILDecoder
        return isinstance(decoder, MILDecoder)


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
            batch_data: Updated with cluster_features and cluster_batch
            extra: Updated with partitioner info for MIL decoder
        """
        # Call partitioner to pool node features → cluster features
        # Partitioner updates batch_data in-place and returns it
        batch_data = self.partitioner(batch_data)
        
        # Store partitioner info for downstream components (e.g., MIL decoder)
        if hasattr(batch_data, 'cluster_batch') and batch_data.cluster_batch is not None:
            batch_size = batch_data.cluster_batch.max().item() + 1
            num_clusters = [
                (batch_data.cluster_batch == i).sum().item() 
                for i in range(batch_size)
            ]
            partitioner_info = {
                'cluster_batch': batch_data.cluster_batch,
                'num_clusters_per_protein': num_clusters
            }
            cluster_presence = getattr(batch_data, 'cluster_presence', None)
            if cluster_presence is not None:
                threshold = getattr(batch_data, 'cluster_presence_threshold', 0.5)
                active_counts = [
                    (
                        (
                            cluster_presence[batch_data.cluster_batch == i]
                            > float(threshold)
                        ).sum().item()
                    )
                    for i in range(batch_size)
                ]
                partitioner_info['cluster_presence'] = cluster_presence
                partitioner_info['cluster_presence_threshold'] = threshold
                partitioner_info['num_active_clusters_per_protein'] = active_counts
            if hasattr(batch_data, 'cluster_presence_per_graph'):
                partitioner_info['cluster_presence_per_graph'] = (
                    batch_data.cluster_presence_per_graph
                )
            if hasattr(batch_data, 'seed_indices_per_graph'):
                partitioner_info['seed_indices_per_graph'] = (
                    batch_data.seed_indices_per_graph
                )
            if hasattr(batch_data, 'seed_scores_per_graph'):
                partitioner_info['seed_scores_per_graph'] = (
                    batch_data.seed_scores_per_graph
                )
            if (
                hasattr(batch_data, 'partitioner_interpretability')
                and batch_data.partitioner_interpretability is not None
            ):
                partitioner_info.update(batch_data.partitioner_interpretability)
            extra['partitioner_info'] = partitioner_info

        if hasattr(batch_data, 'partitioner_loss'):
            extra['partitioner_loss'] = batch_data.partitioner_loss
        elif hasattr(batch_data, 'diffpool_loss'):
            extra['partitioner_loss'] = batch_data.diffpool_loss

        if hasattr(batch_data, 'partitioner_metrics'):
            extra['partitioner_metrics'] = batch_data.partitioner_metrics
        elif hasattr(batch_data, 'diffpool_entropy_loss'):
            extra['partitioner_metrics'] = {
                'diffpool_entropy_loss': batch_data.diffpool_entropy_loss,
                'diffpool_link_loss': batch_data.diffpool_link_loss,
                'diffpool_avg_clusters': (
                    batch_data.diffpool_num_clusters_per_graph.float().mean()
                ),
                'diffpool_avg_assignment_confidence': (
                    batch_data.diffpool_avg_assignment_confidence
                ),
            }
        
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
