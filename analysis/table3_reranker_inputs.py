"""
Table 3: what the reranker sees. Qwen2.5-Coder-7B pointwise reranking of the
top-100 of the Code|Desc first stage, with the reranker given Code (baseline),
Code|Desc or Code|Desc|Tags, for every retriever on both datasets.

Bonferroni over the 2 comparisons per dataset x retriever x metric. Per-query
scores come from pytrec_eval (analysis/significance_testing.py). Recall@100 is
unchanged by reranking the top 100 (identical scores, no test).

Usage (after scripts/run_reranking.sh):
    python -m analysis.table3_reranker_inputs
    -> analysis/results/table3_reranker_inputs.{csv,md}
"""

import argparse
import csv
import os
from typing import Dict, List, Optional

from analysis.paper_layout import DATASETS, RETRIEVERS, reranking_run
from analysis.significance_testing import load_qrels, load_run, paired_ttest, per_query_scores

METRICS = [("ndcg_cut_3", "NDCG@3"), ("ndcg_cut_10", "NDCG@10"), ("recall_100", "Recall@100")]
MODES = [("code_only", "Code"), ("code_metadata", "Code|Desc"), ("code_metadata_tags", "Code|Desc|Tags")]
BASELINE = "code_only"

FIRST_STAGE = "metadata_code"  # Table 3: candidates from the Code|Desc first stage


def run_paths(dataset: str, retriever: str) -> Dict[str, Optional[str]]:
    return {mode: reranking_run(dataset, retriever, FIRST_STAGE, mode) for mode, _ in MODES}


def stars(p: Optional[float]) -> str:
    if p is None:
        return ""
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def fmt(v, nd=4) -> str:
    return "–" if v is None else f"{v:.{nd}f}"


def fmt_p(p) -> str:
    return "–" if p is None else ("<0.0001" if p < 1e-4 else f"{p:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default="analysis/results")
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    metric_keys = [m for m, _ in METRICS]

    rows: List[Dict] = []
    for dataset in DATASETS:
        qrels = load_qrels(dataset)
        for retriever, _ in RETRIEVERS:
            paths = run_paths(dataset, retriever)
            missing = [k for k, v in paths.items() if not v]
            if missing:
                print(f"[skip] {dataset} {retriever}: missing {missing}")
                continue
            scores = {k: per_query_scores(load_run(v), qrels, metric_keys) for k, v in paths.items()}
            for metric, mlabel in METRICS:
                base = scores[BASELINE][metric]
                base_mean = sum(base.values()) / len(base)
                rows.append({"dataset": dataset, "retriever": retriever, "metric": mlabel,
                             "input": "Code", "mean": base_mean, "delta": None, "t_stat": None,
                             "p_value": None, "p_bonferroni": None, "n_pairs": len(base)})
                tests = []
                for mode, _ in MODES[1:]:
                    other = scores[mode][metric]
                    if all(base.get(q) == other.get(q) for q in set(base) | set(other)):
                        tests.append((mode, None))
                    else:
                        tests.append((mode, paired_ttest(base, other)))
                m = sum(1 for _, r in tests if r is not None)
                for mode, r in tests:
                    label = dict(MODES)[mode]
                    if r is None:
                        rows.append({"dataset": dataset, "retriever": retriever, "metric": mlabel,
                                     "input": label, "mean": base_mean, "delta": 0.0, "t_stat": None,
                                     "p_value": None, "p_bonferroni": None, "n_pairs": len(base)})
                    else:
                        rows.append({"dataset": dataset, "retriever": retriever, "metric": mlabel,
                                     "input": label, "mean": r["comparison_mean"],
                                     "delta": r["comparison_mean"] - r["baseline_mean"],
                                     "t_stat": r["t_stat"], "p_value": r["p_value"],
                                     "p_bonferroni": min(r["p_value"] * m, 1.0), "n_pairs": r["n_pairs"]})

    csv_path = os.path.join(args.output_dir, "table3_reranker_inputs.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    def cell(dataset, retriever, label, metric):
        return next(r for r in rows if r["dataset"] == dataset and r["retriever"] == retriever
                    and r["input"] == label and r["metric"] == metric)

    lines = ["# Table 3: reranker input (Qwen2.5-Coder-7B, top-100 of the Code|Desc first stage)", "",
             "Paired t-test over queries vs. the Code reranker input; Bonferroni over the 2 "
             "comparisons per dataset x retriever x metric. "
             "* p<0.05, ** p<0.01, *** p<0.001. Recall@100 is unchanged by reranking.", ""]
    for dataset in DATASETS:
        lines += [f"## {dataset}", "",
                  "| Retriever | Reranker input | NDCG@3 | Δ | p (Bonf.) | NDCG@10 | Δ | p (Bonf.) | Recall@100 |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        for retriever, rlabel in RETRIEVERS:
            if not any(r["dataset"] == dataset and r["retriever"] == retriever for r in rows):
                continue
            for i, (_, label) in enumerate(MODES):
                n3 = cell(dataset, retriever, label, "NDCG@3")
                n10 = cell(dataset, retriever, label, "NDCG@10")
                r100 = cell(dataset, retriever, label, "Recall@100")
                d3 = "" if n3["delta"] is None else f"{n3['delta']:+.4f}{stars(n3['p_bonferroni'])}"
                d10 = "" if n10["delta"] is None else f"{n10['delta']:+.4f}{stars(n10['p_bonferroni'])}"
                lines.append(f"| {rlabel if i == 0 else ''} | {label} | {fmt(n3['mean'])} | {d3} | "
                             f"{fmt_p(n3['p_bonferroni']) if i else ''} | {fmt(n10['mean'])} | {d10} | "
                             f"{fmt_p(n10['p_bonferroni']) if i else ''} | {fmt(r100['mean'])} |")
        lines.append("")
    md_path = os.path.join(args.output_dir, "table3_reranker_inputs.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"[save] {csv_path}\n[save] {md_path}")


if __name__ == "__main__":
    main()
