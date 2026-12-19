"""
Entry point for Doc2Query-style pseudo-query generation.

Run before retrieval to create:
    data/generated/doc2query/<dataset>_doc2query.jsonl

Example:
    python generate_doc2query.py --dataset apps --batch_size 16
    python generate_doc2query.py --datasets apps synthetic-text2sql
"""

from src.baselines.doc2query_runner import main

if __name__ == "__main__":
    main()
