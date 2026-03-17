"""
M-CSA catalytic site browser — fetches M-CSA data and builds a static HTML viewer.
"""

from __future__ import annotations

import json
import logging
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

from .blob_viewer import render_mcsa_browser_html

logger = logging.getLogger(__name__)

MCSA_ENTRIES_API = "https://www.ebi.ac.uk/thornton-srv/m-csa/api/entries/?format=json"
RCSB_PDB_DOWNLOAD = "https://files.rcsb.org/download/{pdb_id}.pdb"


def _fetch_paginated(url: str) -> List[Dict]:
    """Fetch all pages of a paginated M-CSA API endpoint."""
    results = []
    next_url: Optional[str] = url
    while next_url:
        with urllib.request.urlopen(next_url, timeout=30) as response:
            data = json.loads(response.read().decode("utf-8"))
        if isinstance(data, list):
            results.extend(data)
            break
        results.extend(data.get("results", []))
        next_url = data.get("next")
    return results


def _parse_entry(record: Dict) -> Optional[Dict]:
    """Extract fields from a raw M-CSA entry record.

    The entries API embeds residues directly; no separate residues call needed.
    Actual field names (verified against live API):
      - mcsa_id, enzyme_name, all_ecs (list of EC strings)
      - residues[*].roles_summary, residues[*].residue_chains[*].{pdb_id,
        chain_name, auth_resid, code, is_reference}
    """
    mcsa_id = str(record.get("mcsa_id", "")).strip()
    if not mcsa_id:
        return None

    enzyme_name = record.get("enzyme_name") or ""

    all_ecs = record.get("all_ecs") or []
    ec_number = all_ecs[0] if all_ecs else ""

    # PDB ID and catalytic residues are inside embedded residues[*].residue_chains[*]
    pdb_id = ""
    catalytic_residues = []

    for res in (record.get("residues") or []):
        roles_summary = res.get("roles_summary") or ""
        function_location = res.get("function_location_abv") or ""

        for chain_rec in (res.get("residue_chains") or []):
            # Only use the reference chain to determine the canonical PDB ID
            if not chain_rec.get("is_reference", False):
                continue

            candidate_pdb = (chain_rec.get("pdb_id") or "").strip().lower()
            if candidate_pdb and not pdb_id:
                pdb_id = candidate_pdb

            resid = chain_rec.get("auth_resid") if chain_rec.get("auth_resid") is not None else chain_rec.get("resid")
            if resid is None:
                continue

            catalytic_residues.append({
                "chain": chain_rec.get("chain_name") or "",
                "resid": int(resid),
                "amino_acid": chain_rec.get("code") or "",
                "role": roles_summary,
                "function_location": function_location,
            })

    if not pdb_id:
        logger.debug("M-CSA entry %s has no reference PDB — skipping", mcsa_id)
        return None

    return {
        "mcsa_id": mcsa_id,
        "enzyme_name": enzyme_name,
        "ec_number": ec_number,
        "pdb_id": pdb_id,
        "catalytic_residues": catalytic_residues,
    }


def fetch_mcsa_data(cache_path: Optional[Path] = None) -> List[Dict]:
    """
    Fetch all M-CSA entries with embedded catalytic residues.

    Returns a list of entry dicts ready for the browser manifest.
    If cache_path is given and exists, loads from cache instead of fetching.
    """
    if cache_path is not None and Path(cache_path).exists():
        logger.info("Loading M-CSA data from cache: %s", cache_path)
        with open(cache_path, "r") as fh:
            cached = json.load(fh)
        if cached:
            return cached
        logger.warning("Cache at %s is empty — re-fetching from API", cache_path)

    logger.info("Fetching M-CSA entries from API...")
    raw_entries = _fetch_paginated(MCSA_ENTRIES_API)
    logger.info("Fetched %d raw entry records", len(raw_entries))

    result = []
    skipped = 0
    for record in raw_entries:
        parsed = _parse_entry(record)
        if parsed is not None:
            result.append(parsed)
        else:
            skipped += 1
    logger.info("Parsed %d entries (%d skipped — no reference PDB)", len(result), skipped)

    if cache_path is not None:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "w") as fh:
            json.dump(result, fh, indent=2)
        logger.info("M-CSA data cached to %s", cache_path)

    return result


def download_pdb(pdb_id: str, dest_dir: Path) -> bool:
    """
    Download a PDB file from RCSB into dest_dir.

    Returns True on success (including when the file already exists),
    False if the download fails.
    """
    dest = dest_dir / f"{pdb_id.lower()}.pdb"
    if dest.exists():
        return True
    url = RCSB_PDB_DOWNLOAD.format(pdb_id=pdb_id.upper())
    try:
        with urllib.request.urlopen(url, timeout=30) as response:
            dest.write_bytes(response.read())
        return True
    except Exception as exc:
        logger.warning("Failed to download PDB %s: %s", pdb_id, exc)
        return False


def build_mcsa_browser(
    output_dir: str,
    *,
    cache_path: Optional[str] = None,
    max_entries: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Build a static M-CSA catalytic site browser bundle.

    Downloads M-CSA data and PDB files, then writes manifest.json and index.html
    under <output_dir>/browser/.

    Returns a summary dict including the local_server_command to serve the result.
    """
    output_path = Path(output_dir)
    browser_dir = output_path / "browser"
    pdb_dir = browser_dir / "assets" / "pdb"
    pdb_dir.mkdir(parents=True, exist_ok=True)

    entries = fetch_mcsa_data(
        cache_path=Path(cache_path) if cache_path else None
    )

    if max_entries is not None:
        entries = entries[:max_entries]

    total = len(entries)
    downloaded_count = 0
    failed_count = 0
    manifest_entries = []

    for entry in entries:
        pdb_id = entry["pdb_id"]
        if not download_pdb(pdb_id, pdb_dir):
            failed_count += 1
            continue
        downloaded_count += 1
        manifest_entries.append({
            "mcsa_id": entry["mcsa_id"],
            "enzyme_name": entry["enzyme_name"],
            "ec_number": entry["ec_number"],
            "pdb_id": pdb_id,
            "pdb_url": f"assets/pdb/{pdb_id.lower()}.pdb",
            "catalytic_residues": entry["catalytic_residues"],
        })

    manifest = {
        "schema_version": 1,
        "total_entries": len(manifest_entries),
        "entries": manifest_entries,
    }
    manifest_path = browser_dir / "manifest.json"
    with open(manifest_path, "w") as fh:
        json.dump(manifest, fh, indent=2)

    index_html = render_mcsa_browser_html(manifest_url="./manifest.json")
    index_path = browser_dir / "index.html"
    index_path.write_text(index_html)

    return {
        "browser_dir": str(browser_dir.resolve()),
        "index_html": str(index_path.resolve()),
        "manifest_path": str(manifest_path.resolve()),
        "total_entries": total,
        "downloaded_count": downloaded_count,
        "failed_count": failed_count,
        "local_server_command": (
            f"python -m http.server 8000 --directory {str(browser_dir.resolve())}"
        ),
    }
