"""
Louvain Partitioner Module

Implements graph partitioning using the Louvain community detection algorithm.
"""

import torch
import networkx as nx
from pathlib import Path
from tqdm import tqdm
from torch_geometric.utils import to_networkx
from loguru import logger

from .base_partitioner import BasePartitioner


class LouvainPartitioner(BasePartitioner):
    """
    Louvain community detection based partitioner.
    
    Uses the Louvain algorithm to partition protein graphs into communities/clusters.
    Partitions are precomputed and cached for efficient loading.
    
    Args:
        seed (int): Random seed for Louvain algorithm (default: 123)
        resolution (float): Resolution parameter for Louvain (default: 1.0)
    """
    
    def __init__(self, seed=123, resolution=1.0, **kwargs):
        super().__init__()
        self.seed = seed
        self.resolution = resolution
        self.partitions = {}  # Dictionary mapping protein_name -> partition list
        
        logger.info(f"Initialized LouvainPartitioner (seed={seed}, resolution={resolution})")
    
    def load_partitions(self, dataset, cache_dir):
        """
        Load partitions from cache or compute them if cache doesn't exist.
        
        Args:
            dataset: PyTorch Geometric dataset containing protein graphs
            cache_dir: Base cache directory path
            
        Returns:
            None (stores partitions internally in self.partitions)
        """
        # Create cache directory structure
        cache_path = Path(cache_dir) / "partitions" / "louvain"
        cache_path.mkdir(parents=True, exist_ok=True)
        
        # Extract dataset parameters from the dataset object
        # The dataset has attributes like edge_types that we need
        edge_types = dataset.edge_types if hasattr(dataset, 'edge_types') else "unknown"
        
        # Construct cache filename
        cache_file = cache_path / f"louvain_partitions_{edge_types}_seed{self.seed}.pt"
        
        # Check if cache exists
        if cache_file.exists():
            logger.info(f"Loading partitions from cache: {cache_file}")
            self.partitions = torch.load(cache_file, map_location='cpu', weights_only=False)
            logger.info(f"Loaded {len(self.partitions)} partitions from cache")
        else:
            logger.info(f"Cache not found, computing partitions...")
            self._compute_partitions(dataset, cache_file)
            logger.info(f"Computed and cached {len(self.partitions)} partitions")
    
    def _compute_partitions(self, dataset, cache_file):
        """
        Compute partitions for all proteins in dataset using Louvain algorithm.
        
        Args:
            dataset: PyTorch Geometric dataset
            cache_file: Path to save computed partitions
        """
        self.partitions = {}
        
        logger.info(f"Computing Louvain partitions for {len(dataset)} proteins...")
        
        for i in tqdm(range(len(dataset)), desc="Computing partitions"):
            # Get data object from dataset
            data = dataset[i]
            
            # Extract protein name
            protein_name = data.name
            
            # Extract edge_index
            edge_index = data.edge_index
            
            # Convert to NetworkX graph
            # Create undirected graph from edge_index
            g = to_networkx(data, to_undirected=True)
            
            # Run Louvain community detection
            communities = nx.community.louvain_communities(
                g, 
                seed=self.seed,
                resolution=self.resolution
            )
            
            # Convert communities to cluster ID list per node
            num_nodes = data.num_nodes
            cluster_ids = [0] * num_nodes  # Initialize with zeros
            
            for cluster_id, community in enumerate(communities):
                for node in community:
                    cluster_ids[node] = cluster_id
            
            # Store partition
            self.partitions[protein_name] = cluster_ids
        
        # Save to cache
        logger.info(f"Saving partitions to cache: {cache_file}")
        torch.save(self.partitions, cache_file)
    
    def get_partition(self, protein_name):
        """
        Get partition for a specific protein.
        
        Args:
            protein_name: Name/ID of the protein
            
        Returns:
            List of cluster IDs per node
            
        Raises:
            KeyError: If protein_name not found in partitions
        """
        if protein_name not in self.partitions:
            raise KeyError(f"Partition for protein '{protein_name}' not found. "
                         f"Available proteins: {len(self.partitions)}")
        
        return self.partitions[protein_name]
    
    def get_num_clusters(self, protein_name):
        """
        Get number of clusters for a specific protein.
        
        Args:
            protein_name: Name/ID of the protein
            
        Returns:
            Number of unique clusters
        """
        partition = self.get_partition(protein_name)
        return len(set(partition))
