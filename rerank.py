# """
# Entry point for CrossEncoder reranking.

# This script reranks the top-k first-stage retrieval results using a CrossEncoder
# and evaluates the reranked output with the standard COIR evaluation pipeline.
# """

# from src.rerankers.crossencoder_reranker import main


# if __name__ == "__main__":
#     main()



"""
Entry point for LLM pointwise reranking.

This script reranks top-k first-stage retrieval results using a decoder LLM.
Each query-document pair is scored independently using the probability of the
next token being "Yes" versus "No".
"""

from src.rerankers.pointwise_reranker import main


if __name__ == "__main__":
    main()


# """
# Entry point for LLM pointwise reranking.

# This script reranks top-k first-stage retrieval results using a decoder LLM.
# Each query-document pair is scored independently using the probability of the
# next token being "Yes" versus "No".
# """

# from src.rerankers.llm_pointwise_reranker import main


# if __name__ == "__main__":
#     main()
