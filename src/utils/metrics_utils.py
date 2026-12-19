import statistics
from typing import Any, Dict, List

import numpy as np


def percentile(values: List[float], p: float) -> float:
    if not values:
        return 0.0

    arr = np.asarray(values, dtype=np.float64)
    return float(np.percentile(arr, p))


def summarize_efficiency(timing: Dict[str, Any], n_queries: int) -> Dict[str, Any]:
    per_query = timing.get("search_seconds_per_query", [])
    total_search = float(timing.get("search_seconds_total", 0.0))

    summary = {
        "retrieval_mode": timing.get("retrieval_mode", "unknown"),
        "candidate_count": timing.get("candidate_count", 0),
        "faiss_enabled": timing.get("faiss_enabled", False),
        "model_load_seconds": round(float(timing.get("model_load_seconds", 0.0)), 4),
        "metadata_load_seconds": round(float(timing.get("metadata_load_seconds", 0.0)), 4),
        "corpus_prepare_seconds": round(float(timing.get("corpus_prepare_seconds", 0.0)), 4),
        "corpus_encode_seconds": round(float(timing.get("corpus_encode_seconds", 0.0)), 4),
        "index_build_seconds": round(float(timing.get("index_build_seconds", 0.0)), 4),
        "query_encode_seconds": round(float(timing.get("query_encode_seconds", 0.0)), 4),
        "search_seconds_total": round(total_search, 4),
        "n_queries": n_queries,
        "query_encoding_ms_per_query": round(
            1000.0 * float(timing.get("query_encode_seconds", 0.0)) / max(n_queries, 1),
            4,
        ),
        "search_ms_per_query_avg": round(
            1000.0 * total_search / max(n_queries, 1),
            4,
        ),
        "queries_per_second_search_only": round(
            n_queries / max(total_search, 1e-12),
            4,
        ),
        "system_snapshots": timing.get("system_snapshots", {}),
    }

    if per_query:
        summary["search_ms_per_query_p50"] = round(
            1000.0 * statistics.median(per_query),
            4,
        )
        summary["search_ms_per_query_p95"] = round(
            1000.0 * percentile(per_query, 95),
            4,
        )
        summary["search_ms_per_query_p99"] = round(
            1000.0 * percentile(per_query, 99),
            4,
        )

    return summary
