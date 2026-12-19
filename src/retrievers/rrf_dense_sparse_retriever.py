import json
from collections import defaultdict
from typing import Any, Dict, List, Optional

from coir.beir.retrieval.search.base import BaseSearch


RRF_RETRIEVAL_MODES = [
    "code_only",
    "metadata_only",
    "metadata_only_with_tags",
    "metadata_only_no_queries",
    "metadata_plus_code",
    "metadata_plus_code_with_tags",
    "doc2query_only",
    "doc2query_plus_code",
    "hyde_code_only",
]


PRETTY_MODE_NAMES = {
    "code_only": "code_only",
    "metadata_only": "metadata_only",
    "metadata_only_with_tags": "metadata_plus_tags",
    "metadata_only_no_queries": "metadata_only_no_queries",
    "metadata_plus_code": "metadata_plus_code",
    "metadata_plus_code_with_tags": "metadata_plus_code_plus_tags",
    "doc2query_only": "doc2query_only",
    "doc2query_plus_code": "doc2query_plus_code",
    "hyde_code_only": "hyde_code_only",
}


def reciprocal_rank_fusion(
    rankings: List[Dict[str, float]],
    top_k: int,
    rrf_k: int = 60,
    weights: Optional[List[float]] = None,
) -> Dict[str, float]:
    if weights is None:
        weights = [1.0] * len(rankings)

    if len(weights) != len(rankings):
        raise ValueError(
            f"weights length {len(weights)} must match rankings length {len(rankings)}"
        )

    fused_scores: Dict[str, float] = defaultdict(float)

    for ranking, weight in zip(rankings, weights):
        sorted_doc_ids = [
            doc_id
            for doc_id, _ in sorted(
                ranking.items(),
                key=lambda x: x[1],
                reverse=True,
            )
        ]

        for rank, doc_id in enumerate(sorted_doc_ids, start=1):
            fused_scores[doc_id] += weight * (1.0 / (rrf_k + rank))

    return dict(
        sorted(
            fused_scores.items(),
            key=lambda x: x[1],
            reverse=True,
        )[:top_k]
    )


class TimedDenseSparseRRFRetriever(BaseSearch):
    """
    RRF over dense and sparse retrieval.

    For each retrieval mode:
        dense(mode) + sparse(mode) -> RRF(mode)

    This is different from TimedRRFHybridRetriever, which does:
        metadata ranking + code ranking -> RRF
    """

    def __init__(
        self,
        dense_retriever: BaseSearch,
        sparse_retriever: BaseSearch,
        retrieval_mode: str,
        rrf_k: int = 60,
        dense_weight: float = 1.0,
        sparse_weight: float = 1.0,
        rrf_candidate_k: int = 1000,
        debug: bool = False,
    ) -> None:
        if retrieval_mode not in RRF_RETRIEVAL_MODES:
            raise ValueError(
                f"Unsupported retrieval_mode={retrieval_mode}. "
                f"Allowed modes: {RRF_RETRIEVAL_MODES}"
            )

        self.dense_retriever = dense_retriever
        self.sparse_retriever = sparse_retriever
        self.retrieval_mode = retrieval_mode
        self.pretty_mode_name = PRETTY_MODE_NAMES.get(retrieval_mode, retrieval_mode)

        self.rrf_k = rrf_k
        self.dense_weight = dense_weight
        self.sparse_weight = sparse_weight
        self.rrf_candidate_k = rrf_candidate_k
        self.debug = debug

        self.timing: Dict[str, Any] = {
            "retriever": "rrf_dense_sparse",
            "retrieval_mode": self.retrieval_mode,
            "pretty_mode_name": self.pretty_mode_name,
            "rrf_k": self.rrf_k,
            "dense_weight": self.dense_weight,
            "sparse_weight": self.sparse_weight,
            "rrf_candidate_k": self.rrf_candidate_k,
        }

    def search(
        self,
        corpus: Dict[str, Dict[str, str]],
        queries: Dict[str, str],
        top_k: int,
        score_function: Optional[str] = None,
        **kwargs: Any,
    ) -> Dict[str, Dict[str, float]]:

        candidate_k = max(top_k, self.rrf_candidate_k)

        if self.debug:
            print("\n" + "=" * 80)
            print("[RRF Dense + Sparse]")
            print(f"retrieval_mode  : {self.retrieval_mode}")
            print(f"candidate_k     : {candidate_k}")
            print(f"final_top_k     : {top_k}")
            print(f"rrf_k           : {self.rrf_k}")
            print(f"dense_weight    : {self.dense_weight}")
            print(f"sparse_weight   : {self.sparse_weight}")
            print("=" * 80)

        dense_results = self.dense_retriever.search(
            corpus=corpus,
            queries=queries,
            top_k=candidate_k,
            score_function=score_function,
            **kwargs,
        )

        sparse_results = self.sparse_retriever.search(
            corpus=corpus,
            queries=queries,
            top_k=candidate_k,
            score_function=score_function,
            **kwargs,
        )

        fused_results: Dict[str, Dict[str, float]] = {}

        all_qids = set(dense_results.keys()) | set(sparse_results.keys())

        for qid in sorted(all_qids):
            dense_ranking = dense_results.get(qid, {})
            sparse_ranking = sparse_results.get(qid, {})

            fused_results[qid] = reciprocal_rank_fusion(
                rankings=[dense_ranking, sparse_ranking],
                top_k=top_k,
                rrf_k=self.rrf_k,
                weights=[self.dense_weight, self.sparse_weight],
            )

        self.timing["dense_timing"] = getattr(self.dense_retriever, "timing", {})
        self.timing["sparse_timing"] = getattr(self.sparse_retriever, "timing", {})
        self.timing["num_queries"] = len(fused_results)

        return fused_results

    def save_timing(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.timing, f, indent=2, ensure_ascii=False)