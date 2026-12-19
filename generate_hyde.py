"""
Entry point for HyDE hypothetical-document generation.

Run before retrieval (with --retriever hyde) to create:
    data/generated/hyde/<dataset>_hyde.jsonl

Example:
    python generate_hyde.py --dataset apps --batch_size 16
    python generate_hyde.py --datasets apps synthetic-text2sql
"""

from src.baselines.hyde_runner import main

if __name__ == "__main__":
    main()
