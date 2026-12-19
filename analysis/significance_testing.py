"""
Shared helpers for the paired significance tests.

Per-query scores are recomputed from saved *_ranked_results.json /
*_reranked_results.json files with pytrec_eval, using the same measure names as
coir's EvaluateRetrieval.evaluate(), so they average to the aggregate metrics
in *_metrics.json. Two runs are compared with a paired t-test
(scipy.stats.ttest_rel) on their shared query ids.
"""

import json
import os
from typing import Any, Dict, List

import pytrec_eval
from scipy import stats

from coir.data_loader import get_tasks


def load_qrels(dataset: str) -> Dict[str, Dict[str, int]]:
    tasks = get_tasks(tasks=[dataset])
    if dataset not in tasks:
        raise ValueError(f"Dataset '{dataset}' was not loaded. Available: {list(tasks.keys())}")
    _corpus, _queries, qrels = tasks[dataset]
    return qrels


def load_run(path: str) -> Dict[str, Dict[str, float]]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Run file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _drop_identical_ids(run: Dict[str, Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    """
    Mirror coir's EvaluateRetrieval.evaluate(..., ignore_identical_ids=True)
    default (query_id == doc_id entries are dropped) so per-query scores here
    match the aggregate metrics already reported for this run.
    """
    return {
        qid: {doc_id: score for doc_id, score in doc_scores.items() if doc_id != qid}
        for qid, doc_scores in run.items()
    }


_TREC_BASE_NAMES = {"ndcg_cut": "ndcg_cut", "map_cut": "map_cut", "recall": "recall", "P": "P"}


def per_query_scores(
    run: Dict[str, Dict[str, float]],
    qrels: Dict[str, Dict[str, int]],
    metrics: List[str],
) -> Dict[str, Dict[str, float]]:
    """Returns {metric_name: {query_id: score}}."""
    run = _drop_identical_ids(run)

    by_base: Dict[str, List[str]] = {}
    for metric in metrics:
        base, _, cutoff = metric.rpartition("_")
        if not base or not cutoff.isdigit():
            raise ValueError(
                f"Unsupported metric '{metric}'. Expected '<base>_<k>', e.g. 'ndcg_cut_10'."
            )
        by_base.setdefault(base, []).append(cutoff)

    measure_strings = set()
    for base, cutoffs in by_base.items():
        trec_base = _TREC_BASE_NAMES.get(base, base)
        measure_strings.add(trec_base + "." + ",".join(sorted(set(cutoffs), key=int)))

    evaluator = pytrec_eval.RelevanceEvaluator(qrels, measure_strings)
    raw_scores = evaluator.evaluate(run)

    out: Dict[str, Dict[str, float]] = {metric: {} for metric in metrics}
    for qid, qmetrics in raw_scores.items():
        for metric in metrics:
            if metric in qmetrics:
                out[metric][qid] = qmetrics[metric]

    return out


def bonferroni_correct(p_values: List[float]) -> List[float]:
    m = len(p_values)
    return [min(p * m, 1.0) for p in p_values]


def paired_ttest(
    baseline_scores: Dict[str, float],
    comparison_scores: Dict[str, float],
) -> Dict[str, Any]:
    common_qids = sorted(set(baseline_scores.keys()) & set(comparison_scores.keys()))

    if len(common_qids) < 2:
        raise ValueError(
            f"Need at least 2 shared query ids for a paired t-test, got {len(common_qids)}."
        )

    baseline_vals = [baseline_scores[qid] for qid in common_qids]
    comparison_vals = [comparison_scores[qid] for qid in common_qids]

    t_stat, p_value = stats.ttest_rel(comparison_vals, baseline_vals)

    return {
        "n_pairs": len(common_qids),
        "baseline_mean": sum(baseline_vals) / len(baseline_vals),
        "comparison_mean": sum(comparison_vals) / len(comparison_vals),
        "t_stat": float(t_stat),
        "p_value": float(p_value),
    }
