"""
Wilcoxon signed-rank significance testing for the three-stage IR pipeline:
first-stage retrieval, LLM reranking, and end-to-end.

Per spec:
  - Test: two-sided paired Wilcoxon signed-rank test (scipy.stats.wilcoxon).
  - Correction: Holm-Bonferroni step-down, applied within documented families.
  - Scores: real per-query NDCG/Recall, recomputed via pytrec_eval from the
    existing saved ranked_results.json / reranked_results.json files -- never
    fabricated, simulated, or estimated.
  - Every per-query mean is verified against the aggregate value already
    reported in the corresponding *_metrics.json before being used in a test;
    a mismatch beyond tolerance stops the run (see verify_mean_matches_reported).

Reuses load_qrels / load_run / per_query_scores from analysis/significance_testing.py
(the existing pytrec_eval-based per-query scorer already built for this project)
rather than re-implementing per-query scoring from scratch.

Data sources (confirmed to exist on disk before this script was written):
  Stage 1 (retrieval, code_only vs metadata_plus_code):
    retrieval_results/apps/{e5-base,sparse}/...
    retrieval_results/synthetic-text2sql/{dense,sparse,rrf_dense_sparse}/...
  Stage 2 (reranking, metadata_plus_code vs metadata_plus_code_with_tags):
    reranking_results/llm_pointwise/{apps,apps_w_tags}/ida_api/...
    reranking_results/llm_pointwise/{synthetic-text2sql,synthetic-text2sql_w_tags}/ida_api/...
  Stage 3 (end-to-end, code_only vs metadata_plus_code, both retrieval+reranking):
    same reranking_results ida_api files as stage 2 (code_only reranked vs
    metadata_plus_code reranked -- the final ranking each condition produces).

Only the dense retriever has reranking output on disk, so Stage 2 and Stage 3
are dense-only. Stage 1 covers every retriever that has both a code_only and a
metadata_plus_code ranked_results.json under retrieval_results/.
"""

import csv
import json
import os
from typing import Any, Dict, List, Optional, Tuple

from scipy import stats

from analysis.significance_testing import load_qrels, load_run, per_query_scores

VERIFY_TOLERANCE = 0.001
ALPHA = 0.05

OUTPUT_DIR = "analysis/significance/wilcoxon"
PER_QUERY_DIR = os.path.join(OUTPUT_DIR, "per_query_scores")


# ---------------------------------------------------------------------------
# Holm-Bonferroni
# ---------------------------------------------------------------------------

def holm_bonferroni(p_values: List[float]) -> List[float]:
    """
    Standard Holm step-down adjustment. Returns adjusted p-values in the same
    order as the input. For the k-th smallest raw p-value (1-indexed) among m
    tests, the adjustment factor is (m - k + 1); adjusted p-values are then
    made non-decreasing in rank order (cumulative max) and capped at 1.0.
    Reject (declare significant) where adjusted p < alpha.
    """
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])

    adjusted_sorted: List[float] = []
    running_max = 0.0
    for rank, idx in enumerate(order):
        factor = m - rank
        val = min(p_values[idx] * factor, 1.0)
        running_max = max(running_max, val)
        adjusted_sorted.append(running_max)

    adjusted = [0.0] * m
    for pos, idx in enumerate(order):
        adjusted[idx] = adjusted_sorted[pos]
    return adjusted


# ---------------------------------------------------------------------------
# Reported-metric lookup + verification
# ---------------------------------------------------------------------------

_METRIC_TO_REPORTED_KEY = {
    "ndcg_cut_1": ("NDCG", "NDCG@1"),
    "ndcg_cut_3": ("NDCG", "NDCG@3"),
    "ndcg_cut_10": ("NDCG", "NDCG@10"),
    "recall_100": ("Recall", "Recall@100"),
    "recall_1000": ("Recall", "Recall@1000"),
}


def load_reported_value(metrics_path: str, metric: str) -> Optional[float]:
    if not os.path.exists(metrics_path):
        return None
    with open(metrics_path, "r", encoding="utf-8") as f:
        d = json.load(f)
    group, key = _METRIC_TO_REPORTED_KEY[metric]
    return d.get(group, {}).get(key)


def verify_mean_matches_reported(
    computed_mean: float,
    reported_mean: Optional[float],
    label: str,
    tolerance: float = VERIFY_TOLERANCE,
) -> None:
    if reported_mean is None:
        print(f"[verify] no reported metrics.json value available for {label}; skipping cross-check.")
        return

    diff = abs(computed_mean - reported_mean)
    if diff > tolerance:
        raise RuntimeError(
            f"VERIFICATION FAILED for {label}: per-query mean recomputed from the saved "
            f"ranked/reranked results ({computed_mean:.5f}) does not match the aggregate value "
            f"already reported in the corresponding metrics.json ({reported_mean:.5f}); "
            f"absolute difference {diff:.5f} exceeds tolerance {tolerance}. "
            f"Stopping per instructions -- investigate before proceeding."
        )
    print(f"[verify] OK  {label}: computed={computed_mean:.5f} reported={reported_mean:.5f} (diff={diff:.6f})")


# ---------------------------------------------------------------------------
# Wilcoxon
# ---------------------------------------------------------------------------

def wilcoxon_paired(
    baseline_scores: Dict[str, float],
    comparison_scores: Dict[str, float],
) -> Dict[str, Any]:
    common_qids = sorted(set(baseline_scores) & set(comparison_scores))
    n_total = len(common_qids)

    if n_total < 1:
        raise ValueError("No shared query ids between baseline and comparison.")

    b = [baseline_scores[q] for q in common_qids]
    c = [comparison_scores[q] for q in common_qids]

    baseline_mean = sum(b) / n_total
    comparison_mean = sum(c) / n_total

    n_nonzero = sum(1 for x, y in zip(b, c) if x != y)

    if n_nonzero == 0:
        # Every paired difference is exactly zero -- wilcoxon is undefined;
        # report explicitly rather than fabricating a statistic.
        return {
            "n_queries": n_total,
            "n_nonzero_diffs": 0,
            "baseline_mean": baseline_mean,
            "comparison_mean": comparison_mean,
            "statistic": float("nan"),
            "p_value": 1.0,
        }

    statistic, p_value = stats.wilcoxon(
        c, b,
        alternative="two-sided",
        zero_method="wilcox",  # scipy default: drop zero-difference pairs
    )

    return {
        "n_queries": n_total,
        "n_nonzero_diffs": n_nonzero,
        "baseline_mean": baseline_mean,
        "comparison_mean": comparison_mean,
        "statistic": float(statistic),
        "p_value": float(p_value),
    }


# ---------------------------------------------------------------------------
# Per-test runner
# ---------------------------------------------------------------------------

def run_one_test(
    dataset: str,
    retriever: str,
    stage: str,
    metric: str,
    baseline_label: str,
    baseline_run_path: str,
    baseline_metrics_path: str,
    comparison_label: str,
    comparison_run_path: str,
    comparison_metrics_path: str,
    qrels: Dict[str, Dict[str, int]],
    save_key: str,
) -> Dict[str, Any]:
    baseline_run = load_run(baseline_run_path)
    comparison_run = load_run(comparison_run_path)

    baseline_scores = per_query_scores(baseline_run, qrels, [metric])[metric]
    comparison_scores = per_query_scores(comparison_run, qrels, [metric])[metric]

    verify_mean_matches_reported(
        computed_mean=sum(baseline_scores.values()) / len(baseline_scores),
        reported_mean=load_reported_value(baseline_metrics_path, metric),
        label=f"{dataset}/{retriever}/{stage}/{baseline_label}/{metric}",
    )
    verify_mean_matches_reported(
        computed_mean=sum(comparison_scores.values()) / len(comparison_scores),
        reported_mean=load_reported_value(comparison_metrics_path, metric),
        label=f"{dataset}/{retriever}/{stage}/{comparison_label}/{metric}",
    )

    result = wilcoxon_paired(baseline_scores, comparison_scores)

    os.makedirs(PER_QUERY_DIR, exist_ok=True)
    per_query_path = os.path.join(PER_QUERY_DIR, f"{save_key}_{metric}.json")
    with open(per_query_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "dataset": dataset,
                "retriever": retriever,
                "stage": stage,
                "metric": metric,
                "baseline_label": baseline_label,
                "comparison_label": comparison_label,
                "baseline_per_query": baseline_scores,
                "comparison_per_query": comparison_scores,
            },
            f,
            indent=2,
        )

    result.update({
        "dataset": dataset,
        "retriever": retriever,
        "stage": stage,
        "metric": metric,
        "baseline": baseline_label,
        "comparison": comparison_label,
        "per_query_scores_path": per_query_path,
    })
    return result


def finalize_family(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    p_values = [r["p_value"] for r in rows]
    adjusted = holm_bonferroni(p_values)
    for row, p_holm in zip(rows, adjusted):
        row["p_value_holm"] = p_holm
        row["significant"] = bool(p_holm < ALPHA)
        row["n_tests_in_family"] = len(rows)
    return rows


# ---------------------------------------------------------------------------
# Stage definitions
# ---------------------------------------------------------------------------

def stage1_jobs() -> List[Tuple[str, str, str]]:
    """(dataset, retriever, safe_embed_model) -- retriever is the directory
    name under retrieval_results/<dataset>/; safe_embed_model is the "/" -> "__"
    encoded model name used in that folder's filenames."""
    return [
        ("apps", "e5-base", "intfloat__e5-base-v2"),
        ("apps", "sparse", "intfloat__e5-base-v2"),
        ("apps", "dense_bge_m3_clean", "BAAI__bge-m3"),
        ("apps", "dense_jina_code_0.5b", "jinaai__jina-code-embeddings-0.5b"),
        ("synthetic-text2sql", "dense", "intfloat__e5-base-v2"),
        ("synthetic-text2sql", "sparse", "intfloat__e5-base-v2"),
        ("synthetic-text2sql", "rrf_dense_sparse", "intfloat__e5-base-v2"),
        ("synthetic-text2sql", "dense_bge_m3", "BAAI__bge-m3"),
        ("synthetic-text2sql", "jina-0.5", "jinaai__jina-code-embeddings-0.5b"),
    ]


def stage1_paths(dataset: str, retriever: str, safe_embed_model: str, mode: str) -> Tuple[str, str]:
    base = f"retrieval_results/{dataset}/{retriever}/{dataset}_{mode}_{safe_embed_model}"
    return f"{base}_ranked_results.json", f"{base}_metrics.json"


STAGE2_3_PATHS = {
    "apps": {
        "code_only": (
            "reranking_results/llm_pointwise/apps/ida_api/apps_dense_code_only_ida_api_reranked_results.json",
            "reranking_results/llm_pointwise/apps/ida_api/apps_dense_code_only_ida_api_metrics.json",
        ),
        "metadata_plus_code": (
            "reranking_results/llm_pointwise/apps/ida_api/apps_dense_metadata_plus_code__reranked_results.json",
            "reranking_results/llm_pointwise/apps/ida_api/apps_dense_metadata_plus_code__metrics.json",
        ),
        "metadata_plus_code_with_tags": (
            "reranking_results/llm_pointwise/apps_w_tags/ida_api/apps_dense_metadata_plus_code_ida_api_metadata_tags_reranked_results.json",
            "reranking_results/llm_pointwise/apps_w_tags/ida_api/apps_dense_metadata_plus_code_ida_api_metadata_tags_metrics.json",
        ),
    },
    "synthetic-text2sql": {
        "code_only": (
            "reranking_results/llm_pointwise/synthetic-text2sql/ida_api/synthetic-text2sql_dense_code_only_ida_api_reranked_results.json",
            "reranking_results/llm_pointwise/synthetic-text2sql/ida_api/synthetic-text2sql_dense_code_only_ida_api_metrics.json",
        ),
        "metadata_plus_code": (
            "reranking_results/llm_pointwise/synthetic-text2sql/ida_api/synthetic-text2sql_dense_metadata_plus_code_ida_api_reranked_results.json",
            "reranking_results/llm_pointwise/synthetic-text2sql/ida_api/synthetic-text2sql_dense_metadata_plus_code_ida_api_metrics.json",
        ),
        "metadata_plus_code_with_tags": (
            "reranking_results/llm_pointwise/synthetic-text2sql_w_tags/ida_api/synthetic-test2sql_dense_metadata_plus_code_ida_api_metadata_tags_reranked_results.json",
            "reranking_results/llm_pointwise/synthetic-text2sql_w_tags/ida_api/synthetic-test2sql_dense_metadata_plus_code_ida_api_metadata_tags_metrics.json",
        ),
    },
}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    all_rows: List[Dict[str, Any]] = []
    qrels_cache: Dict[str, Dict[str, Dict[str, int]]] = {}

    def qrels_for(dataset: str) -> Dict[str, Dict[str, int]]:
        if dataset not in qrels_cache:
            qrels_cache[dataset] = load_qrels(dataset)
        return qrels_cache[dataset]

    # ---- Stage 1: retrieval, code_only vs metadata_plus_code -------------
    print("\n" + "=" * 78)
    print("STAGE 1: first-stage retrieval -- code_only vs metadata_plus_code")
    print("Family = (dataset, retriever); tests = {ndcg_cut_10, recall_100, recall_1000}")
    print("=" * 78)

    for dataset, retriever, safe_embed_model in stage1_jobs():
        qrels = qrels_for(dataset)
        family_rows = []
        for metric in ["ndcg_cut_10", "recall_100", "recall_1000"]:
            baseline_run_path, baseline_metrics_path = stage1_paths(dataset, retriever, safe_embed_model, "code_only")
            comparison_run_path, comparison_metrics_path = stage1_paths(dataset, retriever, safe_embed_model, "metadata_plus_code")

            row = run_one_test(
                dataset=dataset,
                retriever=retriever,
                stage="stage1_retrieval",
                metric=metric,
                baseline_label="code_only",
                baseline_run_path=baseline_run_path,
                baseline_metrics_path=baseline_metrics_path,
                comparison_label="metadata_plus_code",
                comparison_run_path=comparison_run_path,
                comparison_metrics_path=comparison_metrics_path,
                qrels=qrels,
                save_key=f"stage1_{dataset}_{retriever}",
            )
            family_rows.append(row)

        family_rows = finalize_family(family_rows)
        all_rows.extend(family_rows)
        for r in family_rows:
            flag = "*" if r["significant"] else " "
            print(f"{flag} {dataset:20s} {retriever:16s} {r['metric']:12s} "
                  f"delta={r['comparison_mean']-r['baseline_mean']:+.4f} "
                  f"W={r['statistic']:.1f} p={r['p_value']:.4g} p_holm={r['p_value_holm']:.4g}")

    # ---- Stage 2: reranking, metadata_plus_code vs +tags ------------------
    print("\n" + "=" * 78)
    print("STAGE 2: reranking -- metadata_plus_code vs metadata_plus_code_with_tags")
    print("Family = (dataset); retriever fixed to dense (only retriever with reranking output)")
    print("Tests = {ndcg_cut_10, ndcg_cut_3}")
    print("=" * 78)

    for dataset in ["apps", "synthetic-text2sql"]:
        qrels = qrels_for(dataset)
        family_rows = []
        for metric in ["ndcg_cut_10", "ndcg_cut_3"]:
            baseline_run_path, baseline_metrics_path = STAGE2_3_PATHS[dataset]["metadata_plus_code"]
            comparison_run_path, comparison_metrics_path = STAGE2_3_PATHS[dataset]["metadata_plus_code_with_tags"]

            row = run_one_test(
                dataset=dataset,
                retriever="dense",
                stage="stage2_reranking",
                metric=metric,
                baseline_label="metadata_plus_code",
                baseline_run_path=baseline_run_path,
                baseline_metrics_path=baseline_metrics_path,
                comparison_label="metadata_plus_code_with_tags",
                comparison_run_path=comparison_run_path,
                comparison_metrics_path=comparison_metrics_path,
                qrels=qrels,
                save_key=f"stage2_{dataset}_dense",
            )
            family_rows.append(row)

        family_rows = finalize_family(family_rows)
        all_rows.extend(family_rows)
        for r in family_rows:
            flag = "*" if r["significant"] else " "
            print(f"{flag} {dataset:20s} dense             {r['metric']:12s} "
                  f"delta={r['comparison_mean']-r['baseline_mean']:+.4f} "
                  f"W={r['statistic']:.1f} p={r['p_value']:.4g} p_holm={r['p_value_holm']:.4g}")

    # ---- Stage 3: end-to-end, code_only vs metadata_plus_code (final) -----
    print("\n" + "=" * 78)
    print("STAGE 3: end-to-end -- (code_only retrieval+reranking) vs (metadata_plus_code retrieval+reranking)")
    print("Family = (dataset); single test = {ndcg_cut_10} (final reranked ranking)")
    print("=" * 78)

    for dataset in ["apps", "synthetic-text2sql"]:
        qrels = qrels_for(dataset)
        metric = "ndcg_cut_10"
        baseline_run_path, baseline_metrics_path = STAGE2_3_PATHS[dataset]["code_only"]
        comparison_run_path, comparison_metrics_path = STAGE2_3_PATHS[dataset]["metadata_plus_code"]

        row = run_one_test(
            dataset=dataset,
            retriever="dense",
            stage="stage3_end_to_end",
            metric=metric,
            baseline_label="code_only_retrieval_plus_code_only_reranking",
            baseline_run_path=baseline_run_path,
            baseline_metrics_path=baseline_metrics_path,
            comparison_label="metadata_plus_code_retrieval_plus_metadata_plus_code_reranking",
            comparison_run_path=comparison_run_path,
            comparison_metrics_path=comparison_metrics_path,
            qrels=qrels,
            save_key=f"stage3_{dataset}_dense",
        )

        family_rows = finalize_family([row])  # single-test family: holm == raw
        all_rows.extend(family_rows)
        for r in family_rows:
            flag = "*" if r["significant"] else " "
            print(f"{flag} {dataset:20s} dense             {r['metric']:12s} "
                  f"delta={r['comparison_mean']-r['baseline_mean']:+.4f} "
                  f"W={r['statistic']:.1f} p={r['p_value']:.4g} p_holm={r['p_value_holm']:.4g}")

    # ---- Write output CSV --------------------------------------------------
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_path = os.path.join(OUTPUT_DIR, "significance_results.csv")

    fieldnames = [
        "dataset", "retriever", "stage", "metric", "baseline", "comparison",
        "n_queries", "baseline_mean", "comparison_mean", "absolute_difference",
        "relative_improvement", "wilcoxon_statistic", "p_value", "p_value_holm",
        "significant",
    ]

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in all_rows:
            abs_diff = r["comparison_mean"] - r["baseline_mean"]
            rel_improvement = (abs_diff / r["baseline_mean"]) if r["baseline_mean"] not in (0, None) else None
            writer.writerow({
                "dataset": r["dataset"],
                "retriever": r["retriever"],
                "stage": r["stage"],
                "metric": r["metric"],
                "baseline": r["baseline"],
                "comparison": r["comparison"],
                "n_queries": r["n_queries"],
                "baseline_mean": round(r["baseline_mean"], 6),
                "comparison_mean": round(r["comparison_mean"], 6),
                "absolute_difference": round(abs_diff, 6),
                "relative_improvement": round(rel_improvement, 6) if rel_improvement is not None else "",
                "wilcoxon_statistic": r["statistic"],
                "p_value": r["p_value"],
                "p_value_holm": r["p_value_holm"],
                "significant": r["significant"],
            })

    print(f"\n\n[save] {out_path}")
    print(f"[save] per-query score files: {PER_QUERY_DIR}/*.json")
    print(f"[done] {len(all_rows)} total tests across 3 stages")


if __name__ == "__main__":
    main()
