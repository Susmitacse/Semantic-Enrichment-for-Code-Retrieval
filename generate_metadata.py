"""
Entry point for metadata generation.

Run before retrieval to create:
    data/generated/<dataset>_enriched_metadata.jsonl
"""

from src.generation.metadata_runner import main

if __name__ == "__main__":
    main()
