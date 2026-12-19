"""
Entry point for metadata generation.

Run before retrieval to create:
    the <dataset>_enriched_metadata.jsonl annotation file (see data/README.md)
"""

from src.generation.metadata_runner import main

if __name__ == "__main__":
    main()
