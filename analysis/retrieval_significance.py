"""
Paired t-tests for first-stage retrieval against the Code (code-only) baseline.

1. Code vs. Code|Desc (metadata_plus_code) for every retriever;
   Bonferroni over the 3 metrics of each retriever.
2. Every document representation vs. Code for every retriever;
   Bonferroni over all representations x metrics of each retriever.

Per-query scores are recomputed from the saved ranked lists with pytrec_eval
and compared with scipy's paired t-test on the shared query ids (see
analysis/significance_testing.py).

Usage (after scripts/run_retrieval.sh):
    python -m analysis.retrieval_significance
    -> runs/analysis/retrieval_code_vs_desc.{csv,md}
       runs/analysis/retrieval_all_representations.csv
"""

import argparse
import csv
import os
from typing import Any, Dict, List

from analysis.run_layout import DATASETS, RETRIEVERS, retrieval_run
from analysis.significance_testing import load_qrels, load_run, paired_ttest, per_query_scores

METRICS = ["ndcg_cut_10", "recall_100", "recall_1000"]
METRIC_LABELS = {"ndcg_cut_10": "N@10", "recall_100": "R@100", "recall_1000": "R@1K"}

FIELDS = {
    "apps": ["what_it_does", "input_output", "query_variants", "tags"],
    "synthetic-text2sql": ["what_it_does", "query_variants", "database_elements", "operation_tags"],
}


def all_representations(dataset: str) -> List[str]:
    """Every representation compared with Code (one Bonferroni family per retriever)."""
    return (["metadata_only", "metadata_only_with_tags", "metadata_plus_code",
             "metadata_plus_code_with_tags", "rrf_metadata_code", "rrf_metadata_tags_code"]
            + [f"field_{f}_only" for f in FIELDS[dataset]]
            + [f"field_{f}_plus_code" for f in FIELDS[dataset]])


FIELDNAMES = [
    "dataset", "stage", "setting", "baseline", "method", "metric",
    "n_paired_queries", "method_mean", "baseline_mean", "delta", "t_stat",
    "p_value_raw", "n_comparisons_in_family", "p_value_bonferroni",
    "significant_at_0.05", "stars", "method_path", "baseline_path",
]


def stars(p: float) -> str:
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def test_family(dataset, retriever, methods, qrels, cache) -> List[Dict[str, Any]]:
    """Every method x metric against code_only; Bonferroni over the whole family."""
    def scores(path):
        if path not in cache:
            cache[path] = per_query_scores(load_run(path), qrels, METRICS)
        return cache[path]

    base_path = retrieval_run(dataset, retriever, "code_only")
    if base_path is None:
        print(f"[skip] {dataset}/{retriever}: no code_only run")
        return []
    rows = []
    for method in methods:
        path = retrieval_run(dataset, retriever, method)
        if path is None:
            print(f"[skip] {dataset}/{retriever}: no {method} run")
            continue
        for metric in METRICS:
            res = paired_ttest(scores(base_path)[metric], scores(path)[metric])
            rows.append({
                "dataset": dataset, "stage": "retrieval", "setting": retriever,
                "baseline": "code_only", "method": method, "metric": metric,
                "n_paired_queries": res["n_pairs"],
                "method_mean": round(res["comparison_mean"], 5),
                "baseline_mean": round(res["baseline_mean"], 5),
                "delta": round(res["comparison_mean"] - res["baseline_mean"], 5),
                "t_stat": round(res["t_stat"], 5),
                "p_value_raw": res["p_value"],
                "method_path": path, "baseline_path": base_path,
            })
    n = len(rows)
    for row in rows:
        p = min(1.0, row["p_value_raw"] * n)
        row.update({"n_comparisons_in_family": n, "p_value_bonferroni": round(p, 6),
                    "significant_at_0.05": bool(p < 0.05), "stars": stars(p),
                    "p_value_raw": round(row["p_value_raw"], 6)})
    return rows


def save_csv(rows, path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def code_vs_desc_markdown(rows) -> str:
    """Layout: retriever x {Code, Code|Desc}, both datasets side by side, in %."""
    by = {(r["dataset"], r["setting"], r["metric"]): r for r in rows}
    head = " | ".join(f"{ds} {METRIC_LABELS[m]}" for ds in DATASETS for m in METRICS)
    out = ["# First-stage retrieval, Code vs. Code|Desc", "",
           "Scores in %. Change vs. Code in brackets; * p < .05 (paired t-test, Bonferroni over "
           "the 3 metrics of each retriever).", "",
           f"| Retriever | Rep. | {head} |", "|---|---|" + "---:|" * (len(DATASETS) * len(METRICS))]
    for retriever, label in RETRIEVERS:
        code, desc = [], []
        for ds in DATASETS:
            for m in METRICS:
                r = by.get((ds, retriever, m))
                code.append(f"{100 * r['baseline_mean']:.2f}" if r else "–")
                desc.append(f"{100 * r['method_mean']:.2f} ({100 * r['delta']:+.2f}{'*' if r['stars'] else ''})"
                            if r else "–")
        out.append(f"| {label} | Code | " + " | ".join(code) + " |")
        out.append(f"|  | Code\\|Desc | " + " | ".join(desc) + " |")
    return "\n".join(out) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out_dir", default="runs/analysis")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    code_vs_desc, all_reps = [], []
    for dataset in DATASETS:
        print(f"[run] {dataset}: loading qrels")
        qrels = load_qrels(dataset)
        cache: Dict[str, Any] = {}
        for retriever, _ in RETRIEVERS:
            code_vs_desc += test_family(dataset, retriever, ["metadata_plus_code"], qrels, cache)
            all_reps += test_family(dataset, retriever, all_representations(dataset), qrels, cache)

    save_csv(code_vs_desc, os.path.join(args.out_dir, "retrieval_code_vs_desc.csv"))
    with open(os.path.join(args.out_dir, "retrieval_code_vs_desc.md"), "w", encoding="utf-8") as f:
        f.write(code_vs_desc_markdown(code_vs_desc))
    save_csv(all_reps, os.path.join(args.out_dir, "retrieval_all_representations.csv"))
    print(f"[save] {args.out_dir}/retrieval_code_vs_desc.{{csv,md}}, retrieval_all_representations.csv")


if __name__ == "__main__":
    main()
