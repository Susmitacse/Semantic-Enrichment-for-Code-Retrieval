"""
Significance testing for retrieval/reranking mode comparisons.

Recomputes per-query NDCG@10 (primary) / NDCG@1 (secondary), or any other
per-query metric, directly from already-saved ranked_results.json /
reranked_results.json files -- no retrieval/reranking rerun needed. Uses the
same pytrec_eval measure-string convention as coir's
EvaluateRetrieval.evaluate() (see coir/beir/retrieval/evaluation.py) so numbers
line up with the aggregate metrics already reported in *_metrics.json, then
runs a paired t-test (scipy.stats.ttest_rel) between a baseline run and one or
more comparison runs, with Bonferroni correction applied across every
comparison run in one invocation.

Methodology (per project decisions):
  - retrieval significance: every mode vs. code_only, SAME retriever type
    (dense-vs-dense, sparse-vs-sparse, ...) -- one invocation per
    (retriever, dataset) pair, which is also the Bonferroni family.
  - reranking significance: every mode vs. reranking-on-top-of-metadata_plus_code
    first-stage results, same per-(retriever, dataset) pairing rule.
  - primary metric: ndcg_cut_10, secondary: ndcg_cut_1 (also supports
    map_cut_k, recall_k, P_k -- anything pytrec_eval/trec_eval supports).

Result file layout/naming varies by retriever and by run, so this script takes
an explicit baseline path + one or more labeled comparison paths (inline args
or a JSON config) rather than guessing a naming convention.

Usage (inline args):
    python analysis/significance_testing.py \\
        --dataset apps \\
        --family_name apps_dense_retrieval \\
        --baseline code_only=results/apps_code_only_intfloat__e5-base-v2_ranked_results.json \\
        --comparison metadata_only=results/apps_metadata_only_intfloat__e5-base-v2_ranked_results.json \\
        --comparison doc2query_only=results/apps_doc2query_only_intfloat__e5-base-v2_ranked_results.json \\
        --metrics ndcg_cut_10 ndcg_cut_1 \\
        --output_csv analysis/significance/apps_dense_retrieval_significance.csv

Usage (JSON config, recommended when comparing many modes at once):
    python analysis/significance_testing.py --config sig_apps_dense.json --output_csv out.csv

    sig_apps_dense.json:
    {
      "dataset": "apps",
      "family_name": "apps_dense_retrieval",
      "baseline": {"label": "code_only", "path": "..."},
      "comparisons": [
        {"label": "metadata_only", "path": "..."},
        {"label": "doc2query_only", "path": "..."}
      ],
      "metrics": ["ndcg_cut_10", "ndcg_cut_1"]
    }
"""

import argparse
import csv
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


def run_family(
    dataset: str,
    family_name: str,
    baseline: Dict[str, str],
    comparisons: List[Dict[str, str]],
    metrics: List[str],
) -> List[Dict[str, Any]]:
    qrels = load_qrels(dataset)

    baseline_run = load_run(baseline["path"])
    baseline_scores_by_metric = per_query_scores(baseline_run, qrels, metrics)

    rows: List[Dict[str, Any]] = []

    for comparison in comparisons:
        comparison_run = load_run(comparison["path"])
        comparison_scores_by_metric = per_query_scores(comparison_run, qrels, metrics)

        for metric in metrics:
            result = paired_ttest(
                baseline_scores_by_metric[metric],
                comparison_scores_by_metric[metric],
            )

            rows.append({
                "family": family_name,
                "dataset": dataset,
                "baseline": baseline["label"],
                "comparison": comparison["label"],
                "metric": metric,
                "n_paired_queries": result["n_pairs"],
                "baseline_mean": round(result["baseline_mean"], 5),
                "comparison_mean": round(result["comparison_mean"], 5),
                "delta": round(result["comparison_mean"] - result["baseline_mean"], 5),
                "t_stat": round(result["t_stat"], 5),
                "p_value_raw": result["p_value"],
            })

    p_values = [row["p_value_raw"] for row in rows]
    corrected = bonferroni_correct(p_values)

    for row, p_corrected in zip(rows, corrected):
        row["n_comparisons_in_family"] = len(rows)
        row["p_value_bonferroni"] = round(p_corrected, 6)
        row["significant_at_0.05"] = bool(p_corrected < 0.05)
        row["p_value_raw"] = round(row["p_value_raw"], 6)

    return rows


def save_csv(rows: List[Dict[str, Any]], path: str) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    fieldnames = [
        "family", "dataset", "baseline", "comparison", "metric",
        "n_paired_queries", "baseline_mean", "comparison_mean", "delta",
        "t_stat", "p_value_raw", "n_comparisons_in_family",
        "p_value_bonferroni", "significant_at_0.05",
    ]

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _parse_label_path(item: str) -> Dict[str, str]:
    if "=" not in item:
        raise ValueError(f"Expected 'label=path', got: {item}")
    label, path = item.split("=", 1)
    return {"label": label, "path": path}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Paired t-test (Bonferroni-corrected) between a baseline run and one "
            "or more comparison runs, computed from already-saved ranked/reranked "
            "results JSON + qrels -- no retrieval/reranking rerun needed."
        )
    )
    parser.add_argument("--config", type=str, default=None, help="JSON config file (see module docstring).")
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--family_name", type=str, default=None)
    parser.add_argument("--baseline", type=str, default=None, help="label=path")
    parser.add_argument("--comparison", type=str, action="append", default=None, help="label=path (repeatable)")
    parser.add_argument(
        "--metrics", type=str, nargs="+", default=["ndcg_cut_10", "ndcg_cut_1"],
        help="Metric names as '<base>_<k>', e.g. ndcg_cut_10, map_cut_10, recall_100, P_10.",
    )
    parser.add_argument("--output_csv", type=str, required=True)

    args = parser.parse_args()

    if args.config:
        with open(args.config, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        dataset = cfg["dataset"]
        family_name = cfg.get("family_name", dataset)
        baseline = cfg["baseline"]
        comparisons = cfg["comparisons"]
        metrics = cfg.get("metrics", args.metrics)
    else:
        if not args.dataset or not args.baseline or not args.comparison:
            raise ValueError("Provide --config, or --dataset/--baseline/--comparison directly.")
        dataset = args.dataset
        family_name = args.family_name or dataset
        baseline = _parse_label_path(args.baseline)
        comparisons = [_parse_label_path(item) for item in args.comparison]
        metrics = args.metrics

    print(f"[sig] dataset={dataset}")
    print(f"[sig] family={family_name}")
    print(f"[sig] baseline={baseline}")
    print(f"[sig] comparisons={comparisons}")
    print(f"[sig] metrics={metrics}")

    rows = run_family(
        dataset=dataset,
        family_name=family_name,
        baseline=baseline,
        comparisons=comparisons,
        metrics=metrics,
    )

    save_csv(rows, args.output_csv)

    print(f"\n[save] significance results: {args.output_csv}")
    for row in rows:
        flag = "*" if row["significant_at_0.05"] else " "
        print(
            f"[sig] {flag} {row['comparison']:30s} {row['metric']:14s} "
            f"delta={row['delta']:+.4f} t={row['t_stat']:+.3f} "
            f"p_raw={row['p_value_raw']:.5f} p_bonf={row['p_value_bonferroni']:.5f}"
        )


if __name__ == "__main__":
    main()
