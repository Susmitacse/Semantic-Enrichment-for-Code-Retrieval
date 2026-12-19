"""
Entry point for first-stage retrieval (dense, BM25 or RRF) over a chosen text
representation: code, description, description + tags, description + code, ...
"""

from src.retrievers.main import main

if __name__ == "__main__":
    main()
