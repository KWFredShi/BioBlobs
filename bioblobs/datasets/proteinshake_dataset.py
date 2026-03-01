import numpy as np
from tqdm import tqdm
import torch
import math
import torch.utils.data as data
import torch.nn.functional as F
import torch_geometric
import torch_cluster
from torch_geometric.loader import DataLoader
from ..features import _normalize, _rbf
from loguru import logger
import time


def create_dataloader(dataset, batch_size=128, num_workers=0, shuffle=True):
    logger.info(
        f"Creating dataloader with batch_size={batch_size}, num_workers={num_workers}, shuffle={shuffle}"
    )
    return DataLoader(
        dataset,
        num_workers=num_workers,
        batch_size=batch_size,
        shuffle=shuffle,
    )


class ProteinClassificationDataset(data.Dataset):
    """
    A map-style `torch.utils.data.Dataset` for protein classification tasks.
    Transforms JSON/dictionary-style protein structures into featurized protein graphs
    with protein-wise labels for classification.

    Expected data format:
    [
        {
            "name": "protein_id",
            "seq": "SEQUENCE",
            "coords": [[[x,y,z],...], ...],
            "label": class_id  # Integer label for classification
        },
        ...
    ]

    Returns graphs with additional 'y' attribute for classification labels.
    """

    def __init__(
        self,
        data_list,
        num_classes=None,
        cfg=None,
    ):
        super(ProteinClassificationDataset, self).__init__()

        self.data_list = data_list
        self.node_counts = [len(e["seq"]) for e in data_list]
        self.num_classes = num_classes or self._infer_num_classes(data_list)

        # Extract configuration
        if cfg is None:
            raise ValueError("cfg cannot be None")
        self.encoder = cfg.get("encoder", "gvp")
        self.edge_types = cfg.get("edge_types", "knn_30")
        self.num_rbf = cfg.get("num_rbf", 16)
        self.num_positional_embeddings = cfg.get("num_positional_embeddings", 16)
        self.device = cfg.get("device", "cpu")

        self.edge_method, self.edge_value = self._parse_edge_types(self.edge_types)

        self.letter_to_num = {
            "C": 4,
            "D": 3,
            "S": 15,
            "Q": 5,
            "K": 11,
            "I": 9,
            "P": 14,
            "T": 16,
            "F": 13,
            "A": 0,
            "G": 7,
            "H": 8,
            "E": 6,
            "L": 10,
            "R": 1,
            "W": 17,
            "V": 19,
            "N": 2,
            "Y": 18,
            "M": 12,
            "X": 20,  # Unknown amino acid
        }
        self.num_amino_acids = 21  # 20 standard amino acids + X for unknown
        self.num_to_letter = {v: k for k, v in self.letter_to_num.items()}

    def _parse_edge_types(self, edge_types):
        """
        Parse edge_types string to extract method and value.

        Args:
            edge_types: String like "knn_30", "knn_8", "eps_16", etc.

        Returns:
            tuple: (method, value) where method is "knn" or "eps", value is int
        """
        parts = edge_types.split("_")
        if len(parts) != 2:
            raise ValueError(
                f"Invalid edge_types format: {edge_types}. Expected format: 'method_value' (e.g., 'knn_30', 'eps_16')"
            )

        method, value_str = parts
        if method not in ["knn", "eps"]:
            raise ValueError(f"Invalid edge method: {method}. Must be 'knn' or 'eps'")

        try:
            value = int(value_str)
        except ValueError:
            raise ValueError(f"Invalid edge value: {value_str}. Must be an integer")

        return method, value

    def _infer_num_classes(self, data_list):
        labels = [item.get("label", 0) for item in data_list if "label" in item]
        return max(labels) + 1 if labels else 1

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, i):
        if self.encoder == "gvp":
            return self._featurize_as_graph_gvp(self.data_list[i])
        elif self.encoder in ("gearnet", "gearnet_edge"):
            return self._featurize_as_graph_gearnet(self.data_list[i])
        elif self.encoder == "esm":
            raise NotImplementedError("ESM encoder is not yet implemented")
        else:
            raise ValueError(
                f"Unknown encoder: {self.encoder}. "
                f"Supported encoders: 'gvp', 'gearnet', 'gearnet_edge', 'esm'"
            )

    def _featurize_as_graph_gvp(self, protein):
        name = protein["name"]
        with torch.no_grad():
            coords = torch.as_tensor(
                protein["coords"], device=self.device, dtype=torch.float32
            )
            seq = torch.as_tensor(
                [
                    self.letter_to_num.get(a, 20) for a in protein["seq"]
                ],  # Use 20 (X) as default for unknown amino acids
                device=self.device,
                dtype=torch.long,
            )

            # Validate data integrity (preprocessing should ensure this)
            assert len(seq) == coords.shape[0], (
                f"Sequence length {len(seq)} doesn't match coords {coords.shape[0]} for {name}. "
                f"This should be handled by extract_backbone_coords()."
            )
            # Create mask for valid residues (finite coordinates)
            mask = torch.isfinite(coords.sum(dim=(1, 2)))
            coords[~mask] = np.inf

            # Filter sequence to match valid coordinates
            # This ensures seq length matches the number of valid residues
            # seq = seq[mask]

            X_ca = coords[:, 1]  # CA coordinates

            # Construct edges based on method
            if self.edge_method == "knn":
                edge_index = torch_cluster.knn_graph(X_ca, k=self.edge_value)
            elif self.edge_method == "eps":
                edge_index = torch_cluster.radius_graph(X_ca, r=self.edge_value)
            else:
                raise ValueError(f"Unknown edge method: {self.edge_method}")

            pos_embeddings = self._positional_embeddings(edge_index)
            E_vectors = X_ca[edge_index[0]] - X_ca[edge_index[1]]
            rbf = _rbf(E_vectors.norm(dim=-1), D_count=self.num_rbf, device=self.device)

            dihedrals = self._dihedrals(coords)
            orientations = self._orientations(X_ca)
            sidechains = self._sidechains(coords)

            node_s = dihedrals
            node_v = torch.cat([orientations, sidechains.unsqueeze(-2)], dim=-2)
            edge_s = torch.cat([rbf, pos_embeddings], dim=-1)
            edge_v = _normalize(E_vectors).unsqueeze(-2)

            node_s, node_v, edge_s, edge_v = map(
                torch.nan_to_num, (node_s, node_v, edge_s, edge_v)
            )

            # Add classification label
            label = protein.get("label", 0)
            y = torch.tensor(label, dtype=torch.long, device=self.device)

        data = torch_geometric.data.Data(
            x=X_ca,
            seq=seq,
            name=name,
            resnum=protein["resnum"],
            node_s=node_s,
            node_v=node_v,
            edge_s=edge_s,
            edge_v=edge_v,
            edge_index=edge_index,
            mask=mask,
            y=y,
        )
        
        # Attach partition if available in protein dict
        if "partition" in protein and protein["partition"] is not None:
            data.partition = protein["partition"]
        
        return data

    def _featurize_as_graph_gearnet(self, protein):
        name = protein["name"]
        with torch.no_grad():
            coords = torch.as_tensor(
                protein["coords"], device=self.device, dtype=torch.float32
            )
            seq = torch.as_tensor(
                [self.letter_to_num.get(a, 20) for a in protein["seq"]],
                device=self.device,
                dtype=torch.long,
            )

            assert len(seq) == coords.shape[0], (
                f"Sequence length {len(seq)} doesn't match coords {coords.shape[0]} for {name}. "
                f"This should be handled by extract_backbone_coords()."
            )

            mask = torch.isfinite(coords.sum(dim=(1, 2)))
            coords[~mask] = np.inf
            X_ca = coords[:, 1]
            num_nodes = seq.size(0)

            # Build directed sequential edges for offsets: -2, -1, +1, +2.
            seq_edge_src = []
            seq_edge_dst = []
            seq_edge_type = []
            node_idx = torch.arange(num_nodes, device=self.device, dtype=torch.long)
            for rel_id, offset in enumerate([-2, -1, 1, 2]):
                dst = node_idx + offset
                valid = (dst >= 0) & (dst < num_nodes)
                if valid.any():
                    src_valid = node_idx[valid]
                    dst_valid = dst[valid]
                    seq_edge_src.append(src_valid)
                    seq_edge_dst.append(dst_valid)
                    seq_edge_type.append(
                        torch.full(
                            (src_valid.size(0),),
                            rel_id,
                            device=self.device,
                            dtype=torch.long,
                        )
                    )

            if seq_edge_src:
                seq_edge_index = torch.stack(
                    [torch.cat(seq_edge_src), torch.cat(seq_edge_dst)], dim=0
                )
                seq_edge_type = torch.cat(seq_edge_type, dim=0)
            else:
                seq_edge_index = torch.empty(
                    (2, 0), device=self.device, dtype=torch.long
                )
                seq_edge_type = torch.empty((0,), device=self.device, dtype=torch.long)

            # Build spatial edges from configured graph method, as in GVP path.
            if num_nodes <= 1:
                spatial_edge_index = torch.empty(
                    (2, 0), device=self.device, dtype=torch.long
                )
            elif self.edge_method == "knn":
                k = min(self.edge_value, num_nodes - 1)
                if k <= 0:
                    spatial_edge_index = torch.empty(
                        (2, 0), device=self.device, dtype=torch.long
                    )
                else:
                    spatial_edge_index = torch_cluster.knn_graph(X_ca, k=k)
            elif self.edge_method == "eps":
                spatial_edge_index = torch_cluster.radius_graph(X_ca, r=self.edge_value)
            else:
                raise ValueError(f"Unknown edge method: {self.edge_method}")

            spatial_edge_type = torch.full(
                (spatial_edge_index.size(1),),
                4,
                device=self.device,
                dtype=torch.long,
            )

            edge_index = torch.cat([seq_edge_index, spatial_edge_index], dim=1)
            edge_type = torch.cat([seq_edge_type, spatial_edge_type], dim=0)

            # Node features: one-hot amino acid identity (21 classes incl. X).
            node_feat = F.one_hot(seq, num_classes=self.num_amino_acids).float()

            src_idx = edge_index[0]
            dst_idx = edge_index[1]
            seq_dist = (src_idx - dst_idx).abs().clamp(max=10)
            spatial_dist = (X_ca[src_idx] - X_ca[dst_idx]).norm(dim=-1, keepdim=True)

            # Edge features: [src_aa, dst_aa, relation, |i-j|, euclidean_distance]
            edge_feat = torch.cat(
                [
                    F.one_hot(seq[src_idx], num_classes=self.num_amino_acids).float(),
                    F.one_hot(seq[dst_idx], num_classes=self.num_amino_acids).float(),
                    F.one_hot(edge_type, num_classes=5).float(),
                    F.one_hot(seq_dist, num_classes=11).float(),
                    spatial_dist,
                ],
                dim=-1,
            )

            node_feat, edge_feat = map(torch.nan_to_num, (node_feat, edge_feat))

            label = protein.get("label", 0)
            y = torch.tensor(label, dtype=torch.long, device=self.device)

        data = torch_geometric.data.Data(
            x=X_ca,
            seq=seq,
            name=name,
            resnum=protein["resnum"],
            node_feat=node_feat,
            edge_index=edge_index,
            edge_feat=edge_feat,
            edge_type=edge_type,
            mask=mask,
            y=y,
        )

        if "partition" in protein and protein["partition"] is not None:
            data.partition = protein["partition"]

        return data

    def _dihedrals(self, X, eps=1e-7):
        # From https://github.com/jingraham/neurips19-graph-protein-design

        X = torch.reshape(X[:, :3], [3 * X.shape[0], 3])
        dX = X[1:] - X[:-1]
        U = _normalize(dX, dim=-1)
        u_2 = U[:-2]
        u_1 = U[1:-1]
        u_0 = U[2:]

        # Backbone normals
        n_2 = _normalize(torch.linalg.cross(u_2, u_1), dim=-1)
        n_1 = _normalize(torch.linalg.cross(u_1, u_0), dim=-1)

        # Angle between normals
        cosD = torch.sum(n_2 * n_1, -1)
        cosD = torch.clamp(cosD, -1 + eps, 1 - eps)
        D = torch.sign(torch.sum(u_2 * n_1, -1)) * torch.acos(cosD)

        # This scheme will remove phi[0], psi[-1], omega[-1]
        D = F.pad(D, [1, 2])
        D = torch.reshape(D, [-1, 3])
        # Lift angle representations to the circle
        D_features = torch.cat([torch.cos(D), torch.sin(D)], 1)
        return D_features

    def _positional_embeddings(
        self, edge_index, num_embeddings=None, period_range=[2, 1000]
    ):
        # From https://github.com/jingraham/neurips19-graph-protein-design
        num_embeddings = num_embeddings or self.num_positional_embeddings
        d = edge_index[0] - edge_index[1]

        frequency = torch.exp(
            torch.arange(0, num_embeddings, 2, dtype=torch.float32, device=self.device)
            * -(np.log(10000.0) / num_embeddings)
        )
        angles = d.unsqueeze(-1) * frequency
        E = torch.cat((torch.cos(angles), torch.sin(angles)), -1)
        return E

    def _orientations(self, X):
        forward = _normalize(X[1:] - X[:-1])
        backward = _normalize(X[:-1] - X[1:])
        forward = F.pad(forward, [0, 0, 0, 1])
        backward = F.pad(backward, [0, 0, 1, 0])
        return torch.cat([forward.unsqueeze(-2), backward.unsqueeze(-2)], -2)

    def _sidechains(self, X):
        n, origin, c = X[:, 0], X[:, 1], X[:, 2]
        c, n = _normalize(c - origin), _normalize(n - origin)
        bisector = _normalize(c + n)
        perp = _normalize(torch.linalg.cross(c, n))
        vec = -bisector * math.sqrt(1 / 3) - perp * math.sqrt(2 / 3)
        return vec


def download_and_prepare_ec_dataset(cfg):
    """Integrate download_dataset.py workflow into get_dataset().

    Creates PDB+CSV structure if it doesn't exist:
        data_dir/ec_proteinshake/
        ├── pdb/*.pdb
        ├── {split}/train_split.csv, val_split.csv, test_split.csv
        ├── labels.csv (with full EC strings like "1.2.3.4")
        └── token_maps.json (pre-computed token maps for all 4 levels)

    Args:
        cfg: Configuration object containing:
            - data_dir: Base directory for data storage
            - split: Split method ('random' or 'structure')
            - split_similarity_threshold: Similarity threshold for structure-based split
            - test_mode: If True, limit to 100 proteins for testing

    Returns:
        output_dir: Path to ec_proteinshake directory
        token_maps: Dictionary of token maps for all 4 EC levels
        num_classes: Number of classes at level 1
    """
    from pathlib import Path
    from proteinshake.tasks import EnzymeClassTask
    import pandas as pd
    import json

    # Extract parameters from config
    data_dir = cfg.data_dir
    split = cfg.split
    split_similarity_threshold = cfg.split_similarity_threshold
    test_mode = cfg.get("test_mode", False)

    logger.info(
        f"Downloading and preparing EC dataset (split={split}, threshold={split_similarity_threshold})"
    )

    output_dir = Path(data_dir) / "ec_proteinshake"
    pdb_dir = output_dir / "pdb"
    split_dir = output_dir / split

    # Create directories
    pdb_dir.mkdir(parents=True, exist_ok=True)
    split_dir.mkdir(parents=True, exist_ok=True)

    # Load ProteinShake task
    logger.info("Loading EnzymeClassTask from ProteinShake...")
    task = EnzymeClassTask(
        split=split,
        split_similarity_threshold=split_similarity_threshold,
        root=data_dir,
    )

    dataset = task.dataset
    train_index = task.train_index
    val_index = task.val_index
    test_index = task.test_index

    logger.info(
        f"Dataset loaded: {task.size} proteins (train={len(train_index)}, val={len(val_index)}, test={len(test_index)})"
    )

    # Extract num_workers from config
    preprocessing = cfg.get("preprocessing", {})
    if hasattr(preprocessing, "get"):  # DictConfig
        num_workers = preprocessing.get("num_workers", 8)
    else:  # Regular dict or missing
        num_workers = getattr(preprocessing, "num_workers", 8) if preprocessing else 8

    # Process proteins and prepare metadata/tasks
    protein_generator = dataset.proteins(resolution="atom")

    all_labels = {}  # pdb_id -> full EC string (e.g., "1.2.3.4")
    split_assignments = {}  # pdb_id -> split_name
    tasks = []

    logger.info("Loading proteins from ProteinShake and preparing tasks...")
    for idx, protein in enumerate(tqdm(protein_generator, desc="Loading proteins")):
        if test_mode and idx >= 100:
            logger.warning("TEST MODE: Limiting to 100 proteins")
            break

        protein_id = protein["protein"]["ID"].lower()

        # Extract full EC label string
        label_value = protein["protein"]["EC"]
        all_labels[protein_id] = label_value

        # Determine split
        if idx in train_index:
            split_name = "train"
        elif idx in val_index:
            split_name = "val"
        elif idx in test_index:
            split_name = "test"
        else:
            continue

        split_assignments[protein_id] = split_name

        # Prepare task for parallel PDB saving
        pdb_filepath = pdb_dir / f"{protein_id}.pdb"
        tasks.append((protein, pdb_filepath, protein_id))

    logger.info(f"Loaded {len(all_labels)} proteins, prepared {len(tasks)} tasks")

    # Step 3: Save PDB files in parallel
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from ..parallel import _save_single_protein

    if num_workers > 1 and len(tasks) > 1:
        logger.info(f"Saving PDB files using {num_workers} workers...")
        failed_saves = []

        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            futures = {
                executor.submit(_save_single_protein, task): task[2] for task in tasks
            }

            for future in tqdm(
                as_completed(futures), total=len(futures), desc="Saving PDB files"
            ):
                protein_id = futures[future]
                try:
                    pid, success, error = future.result()
                    if not success:
                        failed_saves.append((pid, error))
                except Exception as e:
                    failed_saves.append((protein_id, str(e)))

        if failed_saves:
            logger.warning(f"{len(failed_saves)} proteins failed to save:")
            for pid, error in failed_saves[:5]:  # Show first 5 errors
                logger.warning(f"  {pid}: {error}")
    else:
        # Sequential processing (for num_workers=1 or single file)
        logger.info("Saving PDB files sequentially...")
        for task in tqdm(tasks, desc="Saving PDB files"):
            _save_single_protein(task)

    logger.info(f"Saved {len(all_labels)} PDB files to {pdb_dir}")

    # Pre-compute token maps for all 4 EC levels
    logger.info("Computing token maps for all 4 EC levels...")
    all_ec_labels = set(all_labels.values())
    token_maps = {}

    for level in range(4):
        # Extract labels at this level
        level_labels = set()
        for ec in all_ec_labels:
            ec_parts = ec.split(".")
            if len(ec_parts) > level:
                level_labels.add(ec_parts[level])

        # Create token map: label -> integer
        token_maps[level + 1] = {
            label: idx for idx, label in enumerate(sorted(level_labels))
        }
        logger.info(f"  Level {level + 1}: {len(token_maps[level + 1])} classes")

    # Save token maps to JSON
    token_map_file = output_dir / "token_maps.json"
    with open(token_map_file, "w") as f:
        json.dump(token_maps, f, indent=2)

    # Create labels.csv with full EC strings
    labels_df = pd.DataFrame(
        list(all_labels.items()), columns=["pdb_id", "label"]
    ).sort_values("pdb_id")

    labels_csv = output_dir / "labels.csv"
    labels_df.to_csv(labels_csv, index=False)
    logger.info(
        f"Saved labels.csv ({len(labels_df)} proteins) and token_maps.json ({len(token_maps)} levels)"
    )

    # Create split CSVs
    for split_name in ["train", "val", "test"]:
        pdb_ids = [pid for pid, s in split_assignments.items() if s == split_name]
        split_df = pd.DataFrame({"pdb_id": sorted(pdb_ids)})

        split_csv = split_dir / f"{split_name}_split.csv"
        split_df.to_csv(split_csv, index=False)
        logger.info(f"Saved {split}/{split_name}_split.csv ({len(split_df)} proteins)")

    logger.success(f"EC dataset preparation complete! Output: {output_dir}")

    return output_dir, token_maps, len(token_maps[1])


def load_from_pdb_csv_structure(cfg):
    """Load EC dataset from PDB+CSV structure using Biopandas with parallel processing.

    Expected structure:
        data_dir/ec_proteinshake/
        ├── pdb/*.pdb
        ├── {split}/train_split.csv, val_split.csv, test_split.csv
        ├── labels.csv (with full EC strings)
        └── token_maps.json (pre-computed token maps for all levels)

    Args:
        cfg: Full configuration object containing:
            - datasets.data_dir: Base data directory
            - datasets.dataset_name: Name of dataset (currently 'ec')
            - datasets.split: Split method ('random' or 'structure')
            - datasets.ec_level: EC hierarchy level (1-4), defaults to 1
            - datasets.edge_types: Edge construction method (e.g., 'knn_30')
            - datasets.test_mode: If True, limit to 10 samples per split for testing
            - datasets.preprocessing.min_backbone_completion: Minimum backbone completion rate (default 0.95)
            - datasets.preprocessing.num_workers: Number of parallel workers for PDB parsing (default 4)
            - partitioners.*: Partitioner configuration (optional)

    Returns:
        (train_dataset, val_dataset, test_dataset, num_classes)
    """
    from pathlib import Path
    import pandas as pd
    import json
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from ..parallel import _process_single_pdb

    # Extract parameters from config
    data_dir = cfg.datasets.data_dir
    dataset_name = cfg.datasets.dataset_name
    split = cfg.datasets.split
    ec_level = cfg.datasets.get("ec_level", 1)  # Default to level 1
    edge_types = cfg.datasets.edge_types
    test_mode = cfg.datasets.get("test_mode", False)
    split_similarity_threshold = cfg.datasets.get("split_similarity_threshold", 0.7)

    # Extract preprocessing parameters with defaults
    preprocessing = cfg.datasets.get("preprocessing", {})
    if hasattr(preprocessing, "get"):  # DictConfig
        min_completion = preprocessing.get("min_backbone_completion", 0.95)
        num_workers = preprocessing.get("num_workers", 4)
    else:  # Regular dict or missing
        min_completion = (
            getattr(preprocessing, "min_backbone_completion", 0.95)
            if preprocessing
            else 0.95
        )
        num_workers = getattr(preprocessing, "num_workers", 4) if preprocessing else 4

    logger.info(
        f"Loading {dataset_name} dataset from PDB+CSV structure (split={split}, EC_level={ec_level}, workers={num_workers}, min_completion={min_completion})"
    )

    base_path = Path(data_dir) / "ec_proteinshake"
    pdb_dir = base_path / "pdb"
    split_dir = base_path / split

    # Create cache directory
    cache_dir = base_path / "cache"
    cache_dir.mkdir(exist_ok=True)

    # Load token maps
    token_maps_file = base_path / "token_maps.json"
    with open(token_maps_file, "r") as f:
        token_maps = json.load(f)

    token_map = token_maps[str(ec_level)]
    num_classes = len(token_map)
    logger.info(f"Loaded token map for EC level {ec_level}: {num_classes} classes")

    # Load labels (full EC strings) - keep as strings for now
    labels_df = pd.read_csv(base_path / "labels.csv")
    ec_string_map = {}  # pdb_id -> full EC string

    for _, row in labels_df.iterrows():
        pdb_id = row["pdb_id"]
        ec_full = row["label"]
        ec_string_map[pdb_id] = ec_full

    logger.info(f"Loaded EC strings for {len(ec_string_map)} proteins")

    # Load each split
    structures = {}
    for split_name in ["train", "val", "test"]:
        split_csv = split_dir / f"{split_name}_split.csv"
        pdb_ids = pd.read_csv(split_csv)["pdb_id"].tolist()

        if test_mode:
            pdb_ids = pdb_ids[:10]  # Limit for testing
            logger.warning(
                f"TEST MODE: Limiting {split_name} to {len(pdb_ids)} samples"
            )

        # Check cache first (skip in test_mode to ensure fresh data for testing)
        # Cache stores full EC strings, so it's reusable across all EC levels
        cache_file = (
            cache_dir
            / f"{split}_{split_name}_{edge_types}_{split_similarity_threshold}_cache.pt"
        )
        if cache_file.exists() and not test_mode:
            logger.info(f"Loading {split_name} from cache ({cache_file})")
            start_time = time.time()
            split_structures = torch.load(
                cache_file, map_location="cpu", weights_only=False, mmap=True
            )
            structures[split_name] = split_structures
            logger.info(
                f"  {split_name}: {len(split_structures)} structures loaded from cache in {time.time() - start_time:.2f} seconds"
            )
            continue  # Skip PDB parsing

        split_structures = []
        skipped = 0

        # Prepare tasks for parallel processing (pass EC strings, not integer labels)
        tasks = []
        for pdb_id in pdb_ids:
            pdb_path = pdb_dir / f"{pdb_id}.pdb"
            if not pdb_path.exists():
                logger.warning(f"PDB file not found: {pdb_path}")
                skipped += 1
                continue
            tasks.append((pdb_id, pdb_path, ec_string_map[pdb_id], min_completion))

        # Process PDB files in parallel
        if num_workers > 1 and len(tasks) > 1:
            with ProcessPoolExecutor(max_workers=num_workers) as executor:
                futures = {
                    executor.submit(_process_single_pdb, task): task[0]
                    for task in tasks
                }

                for future in tqdm(
                    as_completed(futures),
                    total=len(futures),
                    desc=f"Loading {split_name}",
                ):
                    pdb_id = futures[future]
                    try:
                        structure, error = future.result()
                        if structure is not None:
                            split_structures.append(structure)
                        else:
                            skipped += 1
                            if error and "Low completion" not in error:
                                logger.debug(f"Skipped {pdb_id}: {error}")
                    except Exception as e:
                        logger.error(f"Error processing {pdb_id}: {e}")
                        skipped += 1
        else:
            # Sequential processing (for num_workers=1 or single file)
            for task in tqdm(tasks, desc=f"Loading {split_name}"):
                pdb_id = task[0]
                structure, error = _process_single_pdb(task)
                if structure is not None:
                    split_structures.append(structure)
                else:
                    skipped += 1
                    if error and "Low completion" not in error:
                        logger.debug(f"Skipped {pdb_id}: {error}")

        structures[split_name] = split_structures
        logger.info(
            f"{split_name}: {len(split_structures)} structures loaded ({skipped} skipped)"
        )

        # Save to cache (skip in test_mode to avoid polluting cache)
        if not test_mode:
            logger.info(f"Saving {split_name} to cache...")
            torch.save(split_structures, cache_file)

    # Convert EC strings to integer labels based on selected EC level
    logger.info(f"Converting EC strings to integer labels for level {ec_level}...")
    for split_name in ["train", "val", "test"]:
        for structure in structures[split_name]:
            ec_full = structure["ec_string"]
            ec_parts = ec_full.split(".")

            if len(ec_parts) > ec_level - 1:
                ec_level_value = ec_parts[ec_level - 1]
                if ec_level_value in token_map:
                    structure["label"] = token_map[ec_level_value]
                else:
                    logger.warning(
                        f"EC level {ec_level} value '{ec_level_value}' not in token_map for {structure['name']}"
                    )
                    structure["label"] = 0  # Default to 0 if not found
            else:
                logger.warning(
                    f"EC string '{ec_full}' has fewer than {ec_level} levels for {structure['name']}"
                )
                structure["label"] = 0  # Default to 0 if not enough levels

    # Load/generate partitions if partitioner is enabled
    if cfg.get('partitioners', {}).get('enabled', False):
        logger.info("\nLoading/generating Louvain partitions...")
        for split_name in ["train", "val", "test"]:
            partitions = load_or_generate_partitions(cfg, structures, split_name)

            if partitions is not None:
                split_structures = structures[split_name]

                if len(partitions) != len(split_structures):
                    logger.error(
                        f"Partition count mismatch for {split_name}: "
                        f"{len(partitions)} partitions vs {len(split_structures)} structures"
                    )
                    continue

                for structure, partition in zip(split_structures, partitions):
                    structure["partition"] = partition

                logger.success(f"  {split_name}: {len(partitions)} partitions attached")
    else:
        logger.info("Partitioner disabled, skipping partition generation")
    
    # Create datasets using existing ProteinClassificationDataset
    train_dataset = ProteinClassificationDataset(
        structures["train"], num_classes=num_classes, cfg=cfg.datasets
    )
    val_dataset = ProteinClassificationDataset(
        structures["val"], num_classes=num_classes, cfg=cfg.datasets
    )
    test_dataset = ProteinClassificationDataset(
        structures["test"], num_classes=num_classes, cfg=cfg.datasets
    )

    logger.success(
        f"Datasets created: train={len(train_dataset)}, val={len(val_dataset)}, test={len(test_dataset)}"
    )

    return train_dataset, val_dataset, test_dataset, num_classes


def get_dataset(cfg):
    """
    Get train, validation, and test datasets for the specified protein classification task.

    For EC dataset: Uses PDB+CSV structure with Biopandas parsing and parallel processing.
    For GO dataset: Delegates to go_dataset.py (unchanged).
    Other datasets: Not yet implemented.

    Args:
        cfg: Full configuration object (DictConfig or dict) containing:
            - datasets.dataset_name (str): Name of the dataset ('ec', 'go')
            - datasets.split (str): Split method ('random', 'structure')
            - datasets.split_similarity_threshold (float): Similarity threshold for splitting
            - datasets.data_dir (str): Directory to store/load data files
            - datasets.test_mode (bool): If True, limit datasets to small sizes for testing
            - datasets.edge_types (str): Edge construction method and value (e.g., 'knn_30', 'eps_16')
            - datasets.ec_level (int, optional): EC hierarchy level (1-4), defaults to 1
            - datasets.preprocessing.num_workers (int): Number of parallel workers for PDB parsing (default 4)
            - datasets.preprocessing.min_backbone_completion (float): Minimum backbone completion (default 0.95)
            - partitioners.*: Partitioner configuration (optional)

    Returns:
        tuple: (train_dataset, val_dataset, test_dataset, num_classes)
    """
    from pathlib import Path

    # Extract parameters from config
    dataset_name = cfg.datasets.dataset_name
    data_dir = cfg.datasets.data_dir
    split = cfg.datasets.split

    if dataset_name == "ec":
        # Check if PDB+CSV structure exists
        base_path = Path(data_dir) / "ec_proteinshake"
        pdb_dir = base_path / "pdb"
        split_dir = base_path / split
        labels_file = base_path / "labels.csv"
        token_maps_file = base_path / "token_maps.json"

        # Check if pdb directory has files (not just exists)
        pdb_has_files = pdb_dir.exists() and any(pdb_dir.iterdir())

        # If not exists or token_maps missing or pdb directory is empty, run integrated download
        if not (
            pdb_has_files
            and split_dir.exists()
            and labels_file.exists()
            and token_maps_file.exists()
        ):
            logger.warning(
                f"PDB+CSV structure not found or incomplete at {base_path}, creating it now..."
            )
            download_and_prepare_ec_dataset(cfg)
        else:
            logger.info(f"Found existing PDB+CSV structure at {base_path}")

        # Load using Biopandas with parallel processing
        return load_from_pdb_csv_structure(cfg)

    else:
        raise ValueError(
            f"Unknown dataset: {dataset_name}. Only 'ec' and 'go' are currently supported."
        )


def get_partition_cache_path(cfg, split_set: str):
    """Generate cache file path for partitions from config."""
    from pathlib import Path
    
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


def load_or_generate_partitions(cfg, structures_dict, split_set: str):
    """
    Load partitions from cache or generate them if missing.
    
    Auto-triggers partition generation if cache doesn't exist.
    
    Args:
        cfg: Configuration with partitioners settings
        structures_dict: Dict mapping split names to structure lists
        split_set: Name of split ('train', 'val', 'test')
    
    Returns:
        List of partition tensors (one per structure)
    """
    from pathlib import Path
    from datetime import datetime
    
    # Check if partitioner is enabled
    if not cfg.partitioners.get('enabled', False):
        logger.info("Partitioner disabled, skipping partition loading")
        return None
    
    cache_path = get_partition_cache_path(cfg, split_set)
    
    # Try to load from cache
    if cache_path.exists() and not cfg.partitioners.cache.get('overwrite', False):
        logger.info(f"Loading {split_set} partitions from cache: {cache_path}")
        try:
            cache_data = torch.load(cache_path, weights_only=False)
            partitions = cache_data['partitions']
            metadata = cache_data['metadata']
            logger.success(
                f"  Loaded {len(partitions)} partitions "
                f"(avg communities: {metadata['statistics']['avg_communities']:.2f})"
            )
            return partitions
        except Exception as e:
            logger.warning(f"Failed to load cache: {e}. Regenerating partitions...")
    
    # Generate partitions
    logger.info(f"Generating Louvain partitions for {split_set} split...")
    structures = structures_dict[split_set]
    
    # Import partition generation function from develop_louvain.py logic
    from ..parallel import generate_louvain_partitions
    
    partitions = generate_louvain_partitions(
        structures=structures,
        cfg=cfg,
        split_set=split_set
    )
    
    # Save to cache
    if cfg.partitioners.cache.get('enabled', True):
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
        logger.success(f"Saved partitions to cache: {cache_path}")
    
    return partitions
