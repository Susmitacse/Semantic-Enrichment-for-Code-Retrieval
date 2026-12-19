"""
Pairwise paired t-tests between reranker inputs, with the first stage fixed to
metadata_code retrieval (RERANK/ final runs), per (dataset, retriever):

  A: rerank:code          vs rerank:code+metadata
  B: rerank:code          vs rerank:code+metadata+tags
  C: rerank:code+metadata vs rerank:code+metadata+tags

Bonferroni over every row (3 comparisons x metrics) of one (dataset,
retriever) family. delta = second - first, so a positive t_stat means the
richer reranker input is better.

Usage:
    PYTHONPATH=. python analysis/reranker_input_significance.py
    -> analysis/significance/reranker_inputs/{reranker_input_significance.csv,tables.md}
"""

import argparse
import os
from typing import Any, Dict, List

from analysis.code_only_baseline_significance import (
    METRIC_LABELS,
    RERANK_RETRIEVERS,
    save_csv,
    stars,
    test_group,
)
from analysis.proposed_method_significance import rerank_path
from analysis.significance_testing import load_qrels

# label -> (group, first-stage folder, rerank mode) for rerank_path(); all use
# metadata_code first-stage retrieval.
INPUTS = {
    "code": ("code_prompt", "metadata_code", "code_only"),
    "code+metadata": ("meta", "code_metadata", "code_metadata"),
    "code+metadata+tags": ("meta", "code_metadata_tags", "code_metadata_tags"),
}
COMPARISONS = [
    ("A", "code", "code+metadata"),
    ("B", "code", "code+metadata+tags"),
    ("C", "code+metadata", "code+metadata+tags"),
]


def family_rows(dataset, retriever, metrics, qrels, cache) -> List[Dict[str, Any]]:
    rows = []
    for tag, first, second in COMPARISONS:
        group = {
            "setting": retriever,
            "baseline": (first, rerank_path(dataset, retriever, *INPUTS[first])),
            "methods": [(second, rerank_path(dataset, retriever, *INPUTS[second]))],
        }
        for row in test_group(dataset, "reranking", group, metrics, qrels, cache):
            row["setting"] = f"{retriever} [{tag}]"
            rows.append(row)
    # re-correct over the whole (dataset, retriever) family
    n = len(rows)
    for row in rows:
        p = min(1.0, row["p_value_raw"] * n)
        row["n_comparisons_in_family"] = n
        row["p_value_bonferroni"] = round(p, 6)
        row["significant_at_0.05"] = bool(p < 0.05)
        row["stars"] = stars(p)
    return rows


def markdown(rows: List[Dict[str, Any]], metrics: List[str]) -> str:
    out = [
        "# Reranker input comparisons (first stage: metadata_code retrieval)\n",
        "Paired t-test, Bonferroni-corrected over 3 comparisons x metrics per (dataset, "
        "retriever). Cells: first -> second (delta). Stars on delta: * p<.05, ** p<.01, "
        "*** p<.001 (corrected); no star = not significant.\n",
    ]
    for dataset in dict.fromkeys(r["dataset"] for r in rows):
        out.append(f"## {dataset}\n")
        out.append("| retriever | comparison | " + " | ".join(METRIC_LABELS.get(m, m) for m in metrics) + " |")
        out.append("|---|---|" + "---:|" * len(metrics))
        sub = [r for r in rows if r["dataset"] == dataset]
        for setting in dict.fromkeys(r["setting"] for r in sub):
            by_m = {r["metric"]: r for r in sub if r["setting"] == setting}
            any_r = next(iter(by_m.values()))
            cells = [f"{by_m[m]['baseline_mean']:.4f} -> {by_m[m]['method_mean']:.4f} "
                     f"({by_m[m]['delta']:+.4f}{by_m[m]['stars']})" for m in metrics]
            out.append(f"| {setting} | {any_r['baseline']} vs {any_r['method']} | " + " | ".join(cells) + " |")
        out.append("")
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--output_dir", default="analysis/significance/reranker_inputs")
    parser.add_argument("--datasets", nargs="+", default=["apps", "synthetic-text2sql"])
    parser.add_argument("--metrics", nargs="+", default=["ndcg_cut_10", "ndcg_cut_1"])
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    rows: List[Dict[str, Any]] = []
    for dataset in args.datasets:
        qrels = load_qrels(dataset)
        cache: Dict[str, Any] = {}
        for retriever in RERANK_RETRIEVERS:
            rows += family_rows(dataset, retriever, args.metrics, qrels, cache)

    save_csv(rows, os.path.join(args.output_dir, "reranker_input_significance.csv"))
    with open(os.path.join(args.output_dir, "tables.md"), "w", encoding="utf-8") as f:
        f.write(markdown(rows, args.metrics))
    print(f"[save] {args.output_dir}/reranker_input_significance.csv, tables.md")


if __name__ == "__main__":
    main()
