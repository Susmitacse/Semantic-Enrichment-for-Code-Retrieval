"""
Entry point for LLM pointwise reranking.

Reranks the top-k first-stage results with a decoder LLM. Each (query,
document) pair is scored independently as P(yes) / (P(yes) + P(no)) from the
next-token log-probabilities.
"""

from src.rerankers.pointwise_reranker import main


if __name__ == "__main__":
    main()
