import hydra
from omegaconf import DictConfig, OmegaConf
from bioblobs.datasets import get_dataset
import time
from tqdm import tqdm
from multiprocessing import Pool, cpu_count
from functools import partial
from pathlib import Path
import torch
from datetime import datetime

# parent_dir = os.path.abspath(os.path.join(os.getcwd(), ".."))
# sys.path.append(parent_dir)

def extract_graph_data(data_sample, use_mask=True):
    """Extract serializable data from PyG Data object."""
    import torch
    
    num_nodes = data_sample.num_nodes
    edge_index = data_sample.edge_index
    
    if isinstance(edge_index, torch.Tensor):
        edge_index = edge_index.cpu().numpy()
    
    node_mask = None
    if use_mask and hasattr(data_sample, "mask") and data_sample.mask is not None:
        node_mask = data_sample.mask
        if isinstance(node_mask, torch.Tensor):
            node_mask = node_mask.bool().cpu().numpy()
    
    return {
        'num_nodes': num_nodes,
        'edge_index': edge_index,
        'node_mask': node_mask
    }


def louvain_partitioner_from_dict(graph_dict, seed=0):
    """
    Louvain community detection from extracted graph data.
    
    Parameters
    ----------
    graph_dict : dict
        Dictionary with keys: 'num_nodes', 'edge_index', 'node_mask'
    seed : int
        Random seed for Louvain algorithm
    
    Returns
    -------
    part : numpy array, shape [num_nodes]
        part[i] = community id (0..num_comms-1) for node i.
        Nodes outside mask get -1.
    """
    import numpy as np
    import networkx as nx
    
    num_nodes = graph_dict['num_nodes']
    edge_index = graph_dict['edge_index']
    node_mask = graph_dict['node_mask']
    
    # ---- build graph from edge_index ----
    G = nx.Graph()

    if node_mask is None:
        G.add_nodes_from(range(num_nodes))
        edges = edge_index.T.tolist()
        G.add_edges_from(edges)
    else:
        # Only include masked nodes + edges fully inside the mask
        kept = np.where(node_mask)[0].tolist()
        kept_set = set(kept)
        G.add_nodes_from(kept)

        edges = edge_index.T.tolist()
        edges_in = [(u, v) for (u, v) in edges if (u in kept_set and v in kept_set)]
        G.add_edges_from(edges_in)

    # Remove self-loops
    G.remove_edges_from(nx.selfloop_edges(G))

    # If graph is empty / too small, return trivial partition
    if G.number_of_nodes() == 0:
        return np.full(num_nodes, -1, dtype=np.int64)
    if G.number_of_edges() == 0:
        part = np.full(num_nodes, -1, dtype=np.int64)
        # each node in its own community (for included nodes)
        nodes = list(G.nodes())
        for cid, n in enumerate(nodes):
            part[n] = cid
        return part

    comms = nx.community.louvain_communities(G, seed=seed)
    
    # ---- convert communities to partition array ----
    part = np.full(num_nodes, -1, dtype=np.int64)
    for cid, nodes in enumerate(comms):
        for n in nodes:
            part[n] = cid

    return part


def louvain_partitioner(data_sample, *, seed: int = 0, use_mask: bool = True):
    """
    Louvain community detection on a PyG Data object.

    Returns
    -------
    part : torch.LongTensor, shape [num_nodes]
        part[i] = community id (0..num_comms-1) for node i.
        If use_mask=True and data_sample.mask exists, nodes outside mask get -1.
    """
    import torch
    
    graph_dict = extract_graph_data(data_sample, use_mask)
    part_numpy = louvain_partitioner_from_dict(graph_dict, seed)

    return torch.from_numpy(part_numpy).long()


def partition_batch(graph_dicts, seed):
    """Partition a batch of graph dictionaries (helper for parallel processing)."""
    results = []
    for graph_dict in graph_dicts:
        part = louvain_partitioner_from_dict(graph_dict, seed=seed)
        results.append(part)
    return results


def parallel_partition_dataset(dataset, num_workers=None, batch_size=None, 
                                seed=0, use_mask=True):
    """
    Partition dataset using parallel processing.
    
    Parameters
    ----------
    dataset : Dataset
        Input dataset to partition
    num_workers : int, optional
        Number of parallel workers. Defaults to CPU count.
    batch_size : int, optional
        Batch size per worker. If None, automatically determined.
    seed : int
        Random seed for Louvain algorithm
    use_mask : bool
        Whether to use node masks
        
    Returns
    -------
    partitions : list
        List of partition tensors for each sample
    """
    import torch
    
    if num_workers is None:
        num_workers = cpu_count()
    
    if num_workers == 1:
        # Sequential processing
        print("Running in sequential mode...")
        return [louvain_partitioner(sample, seed=seed, use_mask=use_mask) 
                for sample in tqdm(dataset, desc="Partitioning", unit="sample")]
    
    # Extract serializable graph data from all samples
    print("Extracting graph data from dataset...")
    graph_dicts = []
    for sample in tqdm(dataset, desc="Extracting", unit="sample", ncols=100):
        graph_dicts.append(extract_graph_data(sample, use_mask=use_mask))
    
    # Determine batch size
    if batch_size is None:
        batch_size = max(1, len(graph_dicts) // (num_workers * 4))
    
    # Create batches
    batches = []
    for i in range(0, len(graph_dicts), batch_size):
        batch = graph_dicts[i:min(i + batch_size, len(graph_dicts))]
        batches.append(batch)
    
    # Parallel processing with progress bar
    print(f"\n{'='*60}")
    print("Starting parallel partitioning:")
    print(f"  Workers: {num_workers}")
    print(f"  Total samples: {len(dataset)}")
    print(f"  Batch size: {batch_size}")
    print(f"  Number of batches: {len(batches)}")
    print(f"{'='*60}\n")
    
    partition_func = partial(partition_batch, seed=seed)
    
    with Pool(processes=num_workers) as pool:
        batch_results = []
        with tqdm(total=len(batches), 
                  desc="Processing batches", 
                  unit="batch",
                  ncols=100,
                  bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]') as pbar:
            for result in pool.imap(partition_func, batches):
                batch_results.append(result)
                pbar.update(1)
    
    # Flatten results and convert to torch tensors
    print("\nConverting results to tensors...")
    partitions = []
    for batch in batch_results:
        for part in batch:
            partitions.append(torch.from_numpy(part).long())
    
    print(f"✓ Completed: {len(partitions)} samples partitioned\n")
    return partitions


def get_partition_cache_path(cfg, split_set: str) -> Path:
    """Generate cache file path from config."""
    data_dir = Path(cfg.datasets.data_dir)
    cache_dir_name = cfg.partitioners.cache.cache_dir
    cache_dir = data_dir / cache_dir_name
    
    # Build filename from config parameters
    filename = (
        f"{cfg.datasets.dataset_name}_"
        f"{cfg.datasets.split}_"
        f"{cfg.datasets.split_similarity_threshold}_"
        f"{cfg.datasets.edge_types}_"
        f"{split_set}_"
        f"seed{cfg.partitioners.seed}.pt"
    )
    
    return cache_dir / filename


def partition_cache_exists(cfg, split_set: str) -> bool:
    """Check if partition cache exists."""
    cache_path = get_partition_cache_path(cfg, split_set)
    return cache_path.exists()


def save_partition_cache(partitions, cfg, split_set: str):
    """Save partitions with metadata to cache."""
    cache_path = get_partition_cache_path(cfg, split_set)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Compute statistics
    num_communities = [len(torch.unique(p[p >= 0])) for p in partitions]
    
    cache_data = {
        'partitions': partitions,
        'metadata': {
            'num_samples': len(partitions),
            'dataset_name': cfg.datasets.dataset_name,
            'split': cfg.datasets.split,
            'split_similarity_threshold': cfg.datasets.split_similarity_threshold,
            'edge_type': cfg.datasets.edge_types,
            'split_set': split_set,
            'seed': cfg.partitioners.seed,
            'use_mask': cfg.partitioners.use_mask,
            'num_workers': cfg.partitioners.num_workers,
            'timestamp': datetime.now().isoformat(),
            'num_communities': num_communities,
            'statistics': {
                'avg_communities': float(torch.tensor(num_communities).float().mean()),
                'min_communities': int(min(num_communities)),
                'max_communities': int(max(num_communities)),
            }
        }
    }
    
    torch.save(cache_data, cache_path)
    print(f"✓ Saved cache to: {cache_path}")
    print(f"  Samples: {len(partitions)}, Avg communities: {cache_data['metadata']['statistics']['avg_communities']:.2f}")


def load_partition_cache(cfg, split_set: str):
    """Load partitions from cache if available."""
    cache_path = get_partition_cache_path(cfg, split_set)
    
    print(f"Loading partitions from cache: {cache_path}")
    cache_data = torch.load(cache_path)
    
    metadata = cache_data['metadata']
    print(f"  Cached on: {metadata['timestamp']}")
    print(f"  Samples: {metadata['num_samples']}")
    print(f"  Avg communities: {metadata['statistics']['avg_communities']:.2f}")
    
    return cache_data['partitions']


@hydra.main(config_path="./conf", config_name="develop", version_base=None)
def main(cfg: DictConfig):
    print(OmegaConf.to_yaml(cfg))
    
    # Get datasets
    train_dataset, val_dataset, test_dataset, num_classes = get_dataset(cfg.datasets)
    datasets = {
        'train': train_dataset,
        'val': val_dataset,
        'test': test_dataset
    }
    
    print("\nDataset sizes:")
    print(f"  Train: {len(train_dataset)}")
    print(f"  Val: {len(val_dataset)}")
    print(f"  Test: {len(test_dataset)}")
    
    # Get partitioner config
    num_workers = cfg.partitioners.num_workers
    batch_size = cfg.partitioners.batch_size
    seed = cfg.partitioners.seed
    use_mask = cfg.partitioners.use_mask
    cache_enabled = cfg.partitioners.cache.enabled
    overwrite_cache = cfg.partitioners.cache.overwrite

    print("\nPartitioner settings:")
    print(f"  num_workers: {num_workers}")
    print(f"  batch_size: {batch_size if batch_size else 'auto'}")
    print(f"  seed: {seed}")
    print(f"  use_mask: {use_mask}")
    print(f"  cache_enabled: {cache_enabled}")
    print(f"  overwrite_cache: {overwrite_cache}\n")

    # Process each split
    all_partitions = {}
    for split_set, dataset in datasets.items():
        print(f"\n{'='*60}")
        print(f"Processing {split_set.upper()} split ({len(dataset)} samples)")
        print(f"{'='*60}")
        
        # Check cache
        if cache_enabled and not overwrite_cache and partition_cache_exists(cfg, split_set):
            print(f"✓ Cache found for {split_set} split")
            partitions = load_partition_cache(cfg, split_set)
        else:
            # Compute partitions
            if cache_enabled and overwrite_cache:
                print(f"Overwriting cache for {split_set} split")
            
            start_time = time.time()
            partitions = parallel_partition_dataset(
                dataset,
                num_workers=num_workers,
                batch_size=batch_size,
                seed=seed,
                use_mask=use_mask
            )
            end_time = time.time()
            
            print(f"\nTime taken: {end_time - start_time:.2f} seconds")
            print(f"Samples processed: {len(partitions)}")
            print(f"Average time per sample: {(end_time - start_time) / len(partitions):.4f} seconds")
            
            # Save to cache
            if cache_enabled:
                save_partition_cache(partitions, cfg, split_set)
        
        all_partitions[split_set] = partitions
    
    # Summary
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    for split_set, partitions in all_partitions.items():
        num_communities = [len(torch.unique(p[p >= 0])) for p in partitions]
        avg_communities = sum(num_communities) / len(num_communities)
        print(f"{split_set.upper()}:")
        print(f"  Samples: {len(partitions)}")
        print(f"  Avg communities per sample: {avg_communities:.2f}")
        print(f"  Min communities: {min(num_communities)}")
        print(f"  Max communities: {max(num_communities)}")


if __name__ == "__main__":
    main()