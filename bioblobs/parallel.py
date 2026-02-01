"""
Parallel processing utilities for protein dataset preparation.

This module contains worker functions for parallel processing operations
to speed up PDB file I/O and parsing operations.
"""


def _save_single_protein(args):
    """Worker function to save a single protein PDB file in parallel.
    
    Args:
        args: Tuple of (protein_dict, pdb_filepath, protein_id)
    
    Returns:
        Tuple of (protein_id, success, error_msg)
    """
    from bioblobs.datasets.visualization import protein_to_pdb
    from pathlib import Path
    
    protein, pdb_filepath, protein_id = args
    
    try:
        pdb_filepath = Path(pdb_filepath)
        if not pdb_filepath.exists():
            protein_to_pdb(protein, str(pdb_filepath))
        return (protein_id, True, None)
    except Exception as e:
        return (protein_id, False, str(e))


def _process_single_pdb(args):
    """Worker function to process a single PDB file in parallel.
    
    Args:
        args: Tuple of (pdb_id, pdb_path, ec_string, min_completion)
              where ec_string is the full EC number (e.g., "3.1.3.16")
    
    Returns:
        Tuple of (structure_dict or None, error_message or None)
    """
    from bioblobs.atom_representation import (
        parse_pdb_file,
        get_sequence_from_pdb,
        extract_backbone_coords,
        validate_backbone_completion,
    )
    
    pdb_id, pdb_path, ec_string, min_completion = args
    
    try:
        # Parse with Biopandas
        df = parse_pdb_file(str(pdb_path))
        sequence = get_sequence_from_pdb(df)
        
        # Extract backbone coords
        coords, resnums, adjusted_seq = extract_backbone_coords(df, sequence)
        
        # Validate completion
        is_valid, completion_rate = validate_backbone_completion(
            coords, min_completion
        )
        
        if not is_valid:
            return None, f"Low completion rate: {completion_rate:.2%}"
        
        # Create structure dict (store full EC string, not integer label)
        structure = {
            "name": pdb_id,
            "seq": adjusted_seq,
            "coords": coords,
            "ec_string": ec_string,  # Store full EC number (e.g., "3.1.3.16")
            "resnum": resnums,
        }
        
        return structure, None
        
    except Exception as e:
        return None, str(e)


def generate_louvain_partitions(structures, cfg, split_set):
    """
    Generate Louvain partitions for a list of protein structures.
    
    This function uses parallel processing to compute community detection
    on protein graphs using the Louvain algorithm.
    
    Args:
        structures: List of structure dicts with 'coords', 'seq', etc.
        cfg: Full configuration object with datasets and partitioners
        split_set: Name of split ('train', 'val', 'test') for logging
    
    Returns:
        List of partition tensors (one per structure)
    """
    import torch
    import numpy as np
    import networkx as nx
    import torch_cluster
    from tqdm import tqdm
    from multiprocessing import Pool, cpu_count
    from functools import partial
    from loguru import logger
    
    # Extract parameters
    num_workers = cfg.partitioners.get('num_workers', cpu_count())
    batch_size = cfg.partitioners.get('batch_size', None)
    seed = cfg.partitioners.get('seed', 0)
    use_mask = cfg.partitioners.get('use_mask', True)
    edge_types = cfg.datasets.get('edge_types', 'knn_30')
    
    # Parse edge construction method
    edge_method, edge_value = _parse_edge_types(edge_types)
    
    logger.info(f"Generating Louvain partitions for {len(structures)} structures")
    logger.info(f"  Workers: {num_workers}, Edge type: {edge_types}, Seed: {seed}")
    
    # Extract graph data from all structures
    logger.info("Extracting graph data...")
    graph_dicts = []
    for structure in tqdm(structures, desc="Extracting graphs", ncols=100):
        graph_dict = _extract_graph_from_structure(structure, edge_method, edge_value, use_mask)
        graph_dicts.append(graph_dict)
    
    # Generate partitions
    if num_workers == 1 or len(graph_dicts) == 1:
        # Sequential processing
        logger.info("Running in sequential mode...")
        partitions = []
        for graph_dict in tqdm(graph_dicts, desc="Partitioning", ncols=100):
            part_numpy = _louvain_partitioner_from_dict(graph_dict, seed)
            partitions.append(torch.from_numpy(part_numpy).long())
    else:
        # Parallel processing
        if batch_size is None:
            batch_size = max(1, len(graph_dicts) // (num_workers * 4))
        
        # Create batches
        batches = []
        for i in range(0, len(graph_dicts), batch_size):
            batch = graph_dicts[i:min(i + batch_size, len(graph_dicts))]
            batches.append(batch)
        
        logger.info(f"Processing {len(batches)} batches in parallel...")
        partition_func = partial(_partition_batch, seed=seed)
        
        with Pool(processes=num_workers) as pool:
            batch_results = []
            with tqdm(total=len(batches), desc="Processing batches", ncols=100) as pbar:
                for result in pool.imap(partition_func, batches):
                    batch_results.append(result)
                    pbar.update(1)
        
        # Flatten results and convert to torch tensors
        partitions = []
        for batch in batch_results:
            for part in batch:
                partitions.append(torch.from_numpy(part).long())
    
    logger.success(f"Generated {len(partitions)} partitions")
    return partitions


def _parse_edge_types(edge_types):
    """Parse edge_types string to extract method and value."""
    parts = edge_types.split("_")
    if len(parts) != 2:
        raise ValueError(f"Invalid edge_types format: {edge_types}")
    
    method, value_str = parts
    if method not in ["knn", "eps"]:
        raise ValueError(f"Invalid edge method: {method}")
    
    try:
        value = int(value_str)
    except ValueError:
        raise ValueError(f"Invalid edge value: {value_str}")
    
    return method, value


def _extract_graph_from_structure(structure, edge_method, edge_value, use_mask=True):
    """Extract serializable graph data from structure dict."""
    import torch
    import torch_cluster
    import numpy as np
    
    # Get coordinates (CA atoms)
    coords = torch.as_tensor(structure["coords"], dtype=torch.float32)
    X_ca = coords[:, 1]  # CA coordinates
    
    # Create mask for valid residues
    mask = torch.isfinite(X_ca.sum(dim=1))
    
    # Construct edges
    if edge_method == "knn":
        edge_index = torch_cluster.knn_graph(X_ca, k=edge_value)
    elif edge_method == "eps":
        edge_index = torch_cluster.radius_graph(X_ca, r=edge_value)
    else:
        raise ValueError(f"Unknown edge method: {edge_method}")
    
    num_nodes = len(X_ca)
    edge_index_numpy = edge_index.cpu().numpy()
    node_mask = mask.bool().cpu().numpy() if use_mask else None
    
    return {
        'num_nodes': num_nodes,
        'edge_index': edge_index_numpy,
        'node_mask': node_mask
    }


def _louvain_partitioner_from_dict(graph_dict, seed=0):
    """
    Louvain community detection from extracted graph data.
    
    Returns:
        part: numpy array [num_nodes] with cluster IDs (0-based)
              Nodes outside mask get -1
    """
    import numpy as np
    import networkx as nx
    
    num_nodes = graph_dict['num_nodes']
    edge_index = graph_dict['edge_index']
    node_mask = graph_dict['node_mask']
    
    # Build graph
    G = nx.Graph()
    
    if node_mask is None:
        G.add_nodes_from(range(num_nodes))
        edges = edge_index.T.tolist()
        G.add_edges_from(edges)
    else:
        # Only include masked nodes
        kept = np.where(node_mask)[0].tolist()
        kept_set = set(kept)
        G.add_nodes_from(kept)
        
        edges = edge_index.T.tolist()
        edges_in = [(u, v) for (u, v) in edges if (u in kept_set and v in kept_set)]
        G.add_edges_from(edges_in)
    
    # Remove self-loops
    G.remove_edges_from(nx.selfloop_edges(G))
    
    # Handle empty/small graphs
    if G.number_of_nodes() == 0:
        return np.full(num_nodes, -1, dtype=np.int64)
    if G.number_of_edges() == 0:
        part = np.full(num_nodes, -1, dtype=np.int64)
        nodes = list(G.nodes())
        for cid, n in enumerate(nodes):
            part[n] = cid
        return part
    
    # Run Louvain
    comms = nx.community.louvain_communities(G, seed=seed)
    
    # Convert to partition array
    part = np.full(num_nodes, -1, dtype=np.int64)
    for cid, nodes in enumerate(comms):
        for n in nodes:
            part[n] = cid
    
    return part


def _partition_batch(graph_dicts, seed):
    """Partition a batch of graph dictionaries (helper for parallel processing)."""
    results = []
    for graph_dict in graph_dicts:
        part = _louvain_partitioner_from_dict(graph_dict, seed)
        results.append(part)
    return results


def generate_louvain_partitions(structures, cfg, split_set):
    """
    Generate Louvain partitions for a list of protein structures.
    
    Args:
        structures: List of structure dicts with 'coords', 'seq', etc.
        cfg: Configuration with partitioners settings
        split_set: Name of split ('train', 'val', 'test')
    
    Returns:
        List of partition tensors (one per structure)
    """
    import torch
    import numpy as np
    import networkx as nx
    from tqdm import tqdm
    from multiprocessing import Pool, cpu_count
    from functools import partial
    from loguru import logger
    
    # Extract config
    num_workers = cfg.partitioners.get('num_workers', cpu_count())
    batch_size = cfg.partitioners.get('batch_size', None)
    seed = cfg.partitioners.get('seed', 0)
    use_mask = cfg.partitioners.get('use_mask', True)
    
    logger.info(f"Generating partitions with num_workers={num_workers}, seed={seed}")
    
    # Convert structures to graph dicts for parallel processing
    graph_dicts = []
    for structure in tqdm(structures, desc="Extracting graphs", unit="sample", ncols=80):
        graph_dict = _structure_to_graph_dict(structure, cfg, use_mask)
        graph_dicts.append(graph_dict)
    
    # Generate partitions
    if num_workers == 1 or len(graph_dicts) == 1:
        # Sequential processing
        logger.info("Running in sequential mode...")
        partitions = []
        for graph_dict in tqdm(graph_dicts, desc="Partitioning", unit="sample", ncols=80):
            part = _louvain_partitioner_from_dict(graph_dict, seed)
            partitions.append(torch.from_numpy(part).long())
    else:
        # Parallel processing
        if batch_size is None:
            batch_size = max(1, len(graph_dicts) // (num_workers * 4))
        
        # Create batches
        batches = []
        for i in range(0, len(graph_dicts), batch_size):
            batch = graph_dicts[i:min(i + batch_size, len(graph_dicts))]
            batches.append(batch)
        
        logger.info(f"Processing {len(batches)} batches with {num_workers} workers")
        
        partition_func = partial(_partition_batch, seed=seed)
        
        with Pool(processes=num_workers) as pool:
            batch_results = []
            with tqdm(total=len(batches), desc="Processing batches", unit="batch", ncols=80) as pbar:
                for result in pool.imap(partition_func, batches):
                    batch_results.append(result)
                    pbar.update(1)
        
        # Flatten results
        partitions = []
        for batch in batch_results:
            for part in batch:
                partitions.append(torch.from_numpy(part).long())
    
    logger.success(f"Generated {len(partitions)} partitions")
    return partitions


def _structure_to_graph_dict(structure, cfg, use_mask=True):
    """Convert structure dict to graph dict for partition generation."""
    import torch
    import torch_cluster
    import numpy as np
    
    # Extract coordinates
    coords = structure['coords']
    if isinstance(coords, list):
        coords = np.array(coords)
    if isinstance(coords, np.ndarray):
        coords = torch.from_numpy(coords).float()
    
    # Get CA coordinates (index 1)
    X_ca = coords[:, 1]
    num_nodes = len(X_ca)
    
    # Create mask for valid residues
    mask = torch.isfinite(X_ca.sum(dim=-1))
    
    # Build edges using same method as dataset
    edge_types = cfg.get('edge_types', 'knn_30')
    parts = edge_types.split('_')
    method, value = parts[0], int(parts[1])
    
    if method == 'knn':
        edge_index = torch_cluster.knn_graph(X_ca, k=value)
    elif method == 'eps':
        edge_index = torch_cluster.radius_graph(X_ca, r=value)
    else:
        raise ValueError(f"Unknown edge method: {method}")
    
    # Convert to numpy
    edge_index_np = edge_index.cpu().numpy()
    mask_np = mask.cpu().numpy() if use_mask else None
    
    return {
        'num_nodes': num_nodes,
        'edge_index': edge_index_np,
        'node_mask': mask_np
    }


def _louvain_partitioner_from_dict(graph_dict, seed=0):
    """Louvain community detection from graph dict."""
    import numpy as np
    import networkx as nx
    
    num_nodes = graph_dict['num_nodes']
    edge_index = graph_dict['edge_index']
    node_mask = graph_dict['node_mask']
    
    # Build graph
    G = nx.Graph()
    
    if node_mask is None:
        G.add_nodes_from(range(num_nodes))
        edges = edge_index.T.tolist()
        G.add_edges_from(edges)
    else:
        # Only include masked nodes
        kept = np.where(node_mask)[0].tolist()
        kept_set = set(kept)
        G.add_nodes_from(kept)
        
        edges = edge_index.T.tolist()
        edges_in = [(u, v) for (u, v) in edges if (u in kept_set and v in kept_set)]
        G.add_edges_from(edges_in)
    
    # Remove self-loops
    G.remove_edges_from(nx.selfloop_edges(G))
    
    # Handle empty graphs
    if G.number_of_nodes() == 0:
        return np.full(num_nodes, -1, dtype=np.int64)
    if G.number_of_edges() == 0:
        part = np.full(num_nodes, -1, dtype=np.int64)
        nodes = list(G.nodes())
        for cid, n in enumerate(nodes):
            part[n] = cid
        return part
    
    # Run Louvain
    comms = nx.community.louvain_communities(G, seed=seed)
    
    # Convert to partition array
    part = np.full(num_nodes, -1, dtype=np.int64)
    for cid, nodes in enumerate(comms):
        for n in nodes:
            part[n] = cid
    
    return part


def _partition_batch(graph_dicts, seed):
    """Partition a batch of graph dictionaries."""
    results = []
    for graph_dict in graph_dicts:
        part = _louvain_partitioner_from_dict(graph_dict, seed)
        results.append(part)
    return results


def generate_louvain_partitions(structures, cfg, split_set):
    """
    Generate Louvain partitions for a list of protein structures.
    
    Uses parallel processing for efficiency. Partitions are computed based on
    protein graph topology (edge connectivity).
    
    Args:
        structures: List of structure dicts with 'coords', 'seq', etc.
        cfg: Configuration with partitioners settings (num_workers, seed, etc.)
        split_set: Name of split ('train', 'val', 'test') for logging
    
    Returns:
        List of partition tensors (torch.LongTensor) matching structure order
    """
    import torch
    import torch_cluster
    import numpy as np
    import networkx as nx
    from tqdm import tqdm
    from multiprocessing import Pool, cpu_count
    from functools import partial
    from loguru import logger
    
    logger.info(f"Generating Louvain partitions for {len(structures)} structures...")
    
    # Extract config
    num_workers = cfg.partitioners.get('num_workers', cpu_count())
    batch_size = cfg.partitioners.get('batch_size', None)
    seed = cfg.partitioners.get('seed', 0)
    use_mask = cfg.partitioners.get('use_mask', True)
    edge_types = cfg.edge_types
    
    # Parse edge construction method
    edge_method, edge_value = edge_types.split("_")
    edge_value = int(edge_value)
    
    # Build graph dictionaries from structures
    logger.info("Extracting graph topology from structures...")
    graph_dicts = []
    for structure in tqdm(structures, desc="Extracting graphs", ncols=100):
        graph_dict = _extract_graph_from_structure(
            structure, edge_method, edge_value, use_mask
        )
        graph_dicts.append(graph_dict)
    
    # Partition graphs in parallel
    if num_workers == 1:
        logger.info("Running in sequential mode...")
        partitions = [
            _louvain_partitioner_from_dict(g, seed) 
            for g in tqdm(graph_dicts, desc="Partitioning", unit="sample")
        ]
    else:
        # Determine batch size
        if batch_size is None:
            batch_size = max(1, len(graph_dicts) // (num_workers * 4))
        
        # Create batches
        batches = []
        for i in range(0, len(graph_dicts), batch_size):
            batch = graph_dicts[i:min(i + batch_size, len(graph_dicts))]
            batches.append(batch)
        
        logger.info(f"Parallel partitioning: {num_workers} workers, {len(batches)} batches")
        
        partition_func = partial(_partition_batch, seed=seed)
        
        with Pool(processes=num_workers) as pool:
            batch_results = []
            with tqdm(total=len(batches), desc="Processing batches", unit="batch", ncols=100) as pbar:
                for result in pool.imap(partition_func, batches):
                    batch_results.append(result)
                    pbar.update(1)
        
        # Flatten results
        partitions = []
        for batch in batch_results:
            for part in batch:
                partitions.append(torch.from_numpy(part).long())
    
    logger.success(f"Generated {len(partitions)} partitions")
    
    # Convert numpy arrays to torch tensors if needed
    partitions = [
        torch.from_numpy(p).long() if isinstance(p, np.ndarray) else p
        for p in partitions
    ]
    
    return partitions


def _extract_graph_from_structure(structure, edge_method, edge_value, use_mask):
    """Extract graph topology from protein structure for partitioning."""
    import torch
    import torch_cluster
    import numpy as np
    
    coords = torch.tensor(structure['coords'], dtype=torch.float32)
    X_ca = coords[:, 1]  # CA coordinates
    num_nodes = len(X_ca)
    
    # Build edge index
    if edge_method == "knn":
        edge_index = torch_cluster.knn_graph(X_ca, k=edge_value)
    elif edge_method == "eps":
        edge_index = torch_cluster.radius_graph(X_ca, r=edge_value)
    else:
        raise ValueError(f"Unknown edge method: {edge_method}")
    
    edge_index = edge_index.cpu().numpy()
    
    # Create node mask
    node_mask = None
    if use_mask:
        # Check for valid coordinates
        mask = torch.isfinite(coords.sum(dim=(1, 2)))
        node_mask = mask.cpu().numpy()
    
    return {
        'num_nodes': num_nodes,
        'edge_index': edge_index,
        'node_mask': node_mask
    }


def _louvain_partitioner_from_dict(graph_dict, seed=0):
    """
    Louvain community detection from graph dictionary.
    
    Args:
        graph_dict: Dict with 'num_nodes', 'edge_index', 'node_mask'
        seed: Random seed for Louvain algorithm
    
    Returns:
        partition: numpy array [num_nodes] with cluster IDs
    """
    import numpy as np
    import networkx as nx
    
    num_nodes = graph_dict['num_nodes']
    edge_index = graph_dict['edge_index']
    node_mask = graph_dict['node_mask']
    
    # Build NetworkX graph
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
    
    # Handle empty/trivial graphs
    if G.number_of_nodes() == 0:
        return np.full(num_nodes, -1, dtype=np.int64)
    if G.number_of_edges() == 0:
        part = np.full(num_nodes, -1, dtype=np.int64)
        nodes = list(G.nodes())
        for cid, n in enumerate(nodes):
            part[n] = cid
        return part
    
    # Run Louvain algorithm
    comms = nx.community.louvain_communities(G, seed=seed)
    
    # Convert communities to partition array
    part = np.full(num_nodes, -1, dtype=np.int64)
    for cid, nodes in enumerate(comms):
        for n in nodes:
            part[n] = cid
    
    return part


def _partition_batch(graph_dicts, seed):
    """Partition a batch of graph dictionaries (helper for parallel processing)."""
    results = []
    for graph_dict in graph_dicts:
        part = _louvain_partitioner_from_dict(graph_dict, seed=seed)
        results.append(part)
    return results
