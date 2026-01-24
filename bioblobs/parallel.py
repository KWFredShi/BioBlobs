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
