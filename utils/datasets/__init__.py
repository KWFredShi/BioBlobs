"""Dataset utilities for BioBlobs."""

# Import commonly used functions by default
from .proteinshake_dataset import get_dataset, create_dataloader
from .go_dataset import ProteinMultiLabelDataset
from .download_dataset import download_data
from .visualization import protein_to_pdb

# Note: hard_partition_datasets is not imported by default because it loads
# data files at module level. Import explicitly if needed:
# from utils.datasets.hard_partition_datasets import get_partitions, scop, louvain

__all__ = [
    'get_dataset',
    'create_dataloader',
    'ProteinMultiLabelDataset',
    'download_data',
    'protein_to_pdb',
    # 'get_partitions',  # Available via explicit import
    # 'scop',            # Available via explicit import
    # 'louvain',         # Available via explicit import
]
