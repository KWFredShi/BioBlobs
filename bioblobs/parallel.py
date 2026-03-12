"""
Parallel processing utilities for protein dataset preparation.

This module contains worker functions for parallel processing operations
for PDB parsing and Louvain partition generation.
"""


def _save_single_protein(args):
    """Worker function to save a single protein PDB file in parallel.

    Args:
        args: Tuple of (protein_dict, pdb_filepath, protein_id)

    Returns:
        Tuple of (protein_id, success, error_msg)
    """
    from pathlib import Path
    from bioblobs.datasets.visualization import protein_to_pdb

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
        args: Tuple of (pdb_id, pdb_path, target_payload, min_completion)
              where ``target_payload`` is task-specific serializable metadata.

    Returns:
        Tuple of (structure_dict or None, error_message or None)
    """
    from bioblobs.atom_representation import (
        parse_pdb_file,
        get_sequence_from_pdb,
        extract_backbone_coords,
        validate_backbone_completion,
    )

    pdb_id, pdb_path, target_payload, min_completion = args

    try:
        df = parse_pdb_file(str(pdb_path))
        sequence = get_sequence_from_pdb(df)

        coords, resnums, adjusted_seq = extract_backbone_coords(df, sequence)

        is_valid, completion_rate = validate_backbone_completion(coords, min_completion)
        if not is_valid:
            return None, f"Low completion rate: {completion_rate:.2%}"

        structure = {
            "name": pdb_id,
            "seq": adjusted_seq,
            "coords": coords,
            "target_payload": target_payload,
            "resnum": resnums,
        }
        return structure, None

    except Exception as e:
        return None, str(e)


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
    except ValueError as exc:
        raise ValueError(f"Invalid edge value: {value_str}") from exc

    return method, value


def _extract_graph_from_structure(structure, edge_method, edge_value, use_mask=True):
    """Extract graph topology from a protein structure for partitioning."""
    import torch
    import torch_cluster

    coords = torch.as_tensor(structure["coords"], dtype=torch.float32)
    x_ca = coords[:, 1]  # CA coordinates

    if edge_method == "knn":
        edge_index = torch_cluster.knn_graph(x_ca, k=edge_value)
    elif edge_method == "eps":
        edge_index = torch_cluster.radius_graph(x_ca, r=edge_value)
    else:
        raise ValueError(f"Unknown edge method: {edge_method}")

    node_mask = None
    if use_mask:
        # Match dataset masking convention (uses full backbone tuple).
        mask = torch.isfinite(coords.sum(dim=(1, 2)))
        node_mask = mask.cpu().numpy()

    return {
        "num_nodes": len(x_ca),
        "edge_index": edge_index.cpu().numpy(),
        "node_mask": node_mask,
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

    num_nodes = graph_dict["num_nodes"]
    edge_index = graph_dict["edge_index"]
    node_mask = graph_dict["node_mask"]

    g = nx.Graph()

    if node_mask is None:
        g.add_nodes_from(range(num_nodes))
        g.add_edges_from(edge_index.T.tolist())
    else:
        kept = np.where(node_mask)[0].tolist()
        kept_set = set(kept)
        g.add_nodes_from(kept)
        edges_in = [
            (u, v) for (u, v) in edge_index.T.tolist() if u in kept_set and v in kept_set
        ]
        g.add_edges_from(edges_in)

    g.remove_edges_from(nx.selfloop_edges(g))

    if g.number_of_nodes() == 0:
        return np.full(num_nodes, -1, dtype=np.int64)

    if g.number_of_edges() == 0:
        part = np.full(num_nodes, -1, dtype=np.int64)
        for cid, node in enumerate(g.nodes()):
            part[node] = cid
        return part

    communities = nx.community.louvain_communities(g, seed=seed)

    part = np.full(num_nodes, -1, dtype=np.int64)
    for cid, nodes in enumerate(communities):
        for node in nodes:
            part[node] = cid

    return part


def _partition_batch(graph_dicts, seed):
    """Partition a batch of graph dictionaries (helper for parallel processing)."""
    return [_louvain_partitioner_from_dict(graph_dict, seed=seed) for graph_dict in graph_dicts]


def generate_louvain_partitions(structures, cfg, split_set):
    """
    Generate Louvain partitions for a list of protein structures.

    Uses parallel processing for efficiency. Partitions are computed based on
    protein graph topology (edge connectivity).

    Args:
        structures: List of structure dicts with 'coords', 'seq', etc.
        cfg: Full config with datasets and partitioners sections
        split_set: Name of split ('train', 'val', 'test') for logging

    Returns:
        List of partition tensors (torch.LongTensor) matching structure order
    """
    import torch
    from functools import partial
    from multiprocessing import Pool, cpu_count
    from tqdm import tqdm
    from loguru import logger

    num_workers = cfg.partitioners.get("num_workers", cpu_count())
    if num_workers is None or num_workers < 1:
        num_workers = cpu_count()

    batch_size = cfg.partitioners.get("batch_size", None)
    seed = cfg.partitioners.get("seed", 0)
    use_mask = cfg.partitioners.get("use_mask", True)
    edge_types = cfg.datasets.edge_types

    edge_method, edge_value = _parse_edge_types(edge_types)

    logger.info(
        "Generating Louvain partitions for {} split: {} structures", split_set, len(structures)
    )
    logger.info(
        "  Workers: {}, Edge type: {}, Seed: {}, Use mask: {}",
        num_workers,
        edge_types,
        seed,
        use_mask,
    )

    graph_dicts = []
    for structure in tqdm(structures, desc="Extracting graphs", ncols=100):
        graph_dicts.append(
            _extract_graph_from_structure(structure, edge_method, edge_value, use_mask)
        )

    if num_workers == 1 or len(graph_dicts) <= 1:
        logger.info("Running partitioning in sequential mode")
        partitions_np = [
            _louvain_partitioner_from_dict(graph_dict, seed=seed)
            for graph_dict in tqdm(graph_dicts, desc="Partitioning", unit="sample")
        ]
    else:
        if batch_size is None:
            batch_size = max(1, len(graph_dicts) // (num_workers * 4))

        batches = [
            graph_dicts[i : min(i + batch_size, len(graph_dicts))]
            for i in range(0, len(graph_dicts), batch_size)
        ]

        logger.info(
            "Running partitioning in parallel: {} workers, {} batches, batch_size={}",
            num_workers,
            len(batches),
            batch_size,
        )

        partition_func = partial(_partition_batch, seed=seed)
        batch_results = []
        with Pool(processes=num_workers) as pool:
            with tqdm(total=len(batches), desc="Processing batches", unit="batch", ncols=100) as pbar:
                for result in pool.imap(partition_func, batches):
                    batch_results.append(result)
                    pbar.update(1)

        partitions_np = [part for batch in batch_results for part in batch]

    partitions = [
        torch.from_numpy(part).long() if not torch.is_tensor(part) else part.long()
        for part in partitions_np
    ]

    logger.success("Generated {} partitions for {} split", len(partitions), split_set)
    return partitions
