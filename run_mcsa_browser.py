#!/usr/bin/env python3
"""CLI entry point for building the M-CSA catalytic site browser."""

import argparse
import json
import logging

from bioblobs.analysis.mcsa_browser import build_mcsa_browser


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    parser = argparse.ArgumentParser(
        description="Build a static HTML browser for M-CSA catalytic site visualisation."
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Output directory for the browser bundle.",
    )
    parser.add_argument(
        "--cache",
        default=None,
        help="Path to cache downloaded M-CSA data as JSON (avoids re-fetching on subsequent runs).",
    )
    parser.add_argument(
        "--max-entries",
        type=int,
        default=None,
        help="Limit the number of entries processed (useful for testing).",
    )
    args = parser.parse_args()

    summary = build_mcsa_browser(
        args.output_dir,
        cache_path=args.cache,
        max_entries=args.max_entries,
    )

    print(json.dumps(summary, indent=2))
    print(f"\nTo view the browser locally:")
    print(f"  {summary['local_server_command']}")
    print(f"  Then open http://localhost:8000 in your browser.")


if __name__ == "__main__":
    main()
