"""
Table 4: does the annotation help a code-only reranker indirectly?

Qwen2.5-Coder-7B pointwise reranking with the code only (the reranker never sees
metadata), applied to the top-100 of three first-stage representations: code
(baseline), metadata+code, metadata+tags+code. Paired t-tests of the reranked
runs vs. reranking the code first stage, for every retriever (E5, BGE-M3,
Jina-Code, BM25, CodeRankEmbed) on apps and synthetic-text2sql; Bonferroni over
the 2 comparisons per dataset x retriever x metric.

Usage (after scripts/run_reranking.sh):
    python -m analysis.table4_code_only_reranking
    -> analysis/results/table4_code_only_reranking.{csv,md}
"""

import argparse
import csv
import os
from typing import Dict, List, Optional

from analysis.paper_layout import DATASETS, RETRIEVERS, reranking_run
from analysis.significance_testing import load_qrels, load_run, paired_ttest, per_query_scores

METRICS = [("ndcg_cut_3", "NDCG@3"), ("ndcg_cut_10", "NDCG@10"), ("recall_100", "Recall@100")]
FIRST_STAGES = [("code", "Code"), ("metadata_code", "Code|Desc"), ("metadata_tags_code", "Code|Desc|Tags")]
BASELINE = "code"


def run_path(dataset: str, retriever: str, first_stage: str) -> Optional[str]:
    # the reranker always sees only the code; first_stage = where its top-100 came from
    return reranking_run(dataset, retriever, first_stage, "code_only")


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
            paths = {fs: run_path(dataset, retriever, fs) for fs, _ in FIRST_STAGES}
            missing = [k for k, v in paths.items() if not v]
            if missing:
                print(f"[skip] {dataset} {retriever}: missing {missing}")
                continue
            scores = {k: per_query_scores(load_run(v), qrels, metric_keys) for k, v in paths.items()}
            for metric, mlabel in METRICS:
                base = scores[BASELINE][metric]
                rows.append({"dataset": dataset, "retriever": retriever, "metric": mlabel,
                             "first_stage": "Code", "mean": sum(base.values()) / len(base),
                             "delta": None, "t_stat": None, "p_value": None, "p_bonferroni": None,
                             "n_pairs": len(base)})
                tests = [(fs, paired_ttest(base, scores[fs][metric])) for fs, _ in FIRST_STAGES[1:]]
                for fs, r in tests:
                    rows.append({"dataset": dataset, "retriever": retriever, "metric": mlabel,
                                 "first_stage": dict(FIRST_STAGES)[fs], "mean": r["comparison_mean"],
                                 "delta": r["comparison_mean"] - r["baseline_mean"],
                                 "t_stat": r["t_stat"], "p_value": r["p_value"],
                                 "p_bonferroni": min(r["p_value"] * len(tests), 1.0),
                                 "n_pairs": r["n_pairs"]})

    csv_path = os.path.join(args.output_dir, "table4_code_only_reranking.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    def cell(dataset, retriever, label, metric):
        return next(r for r in rows if r["dataset"] == dataset and r["retriever"] == retriever
                    and r["first_stage"] == label and r["metric"] == metric)

    lines = ["# Table 4: code-only reranking (Qwen2.5-Coder-7B, top-100) by first-stage representation", "",
             "The reranker sees only the code. Paired t-test over queries vs. reranking the code "
             "first stage; Bonferroni over the 2 comparisons per dataset x retriever x metric. "
             "* p<0.05, ** p<0.01, *** p<0.001.", ""]
    for dataset in DATASETS:
        lines += [f"## {dataset}", "",
                  "| Retriever | First stage | NDCG@3 | Δ | p (Bonf.) | NDCG@10 | Δ | p (Bonf.) | Recall@100 | Δ | p (Bonf.) |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for retriever, rlabel in RETRIEVERS:
            if not any(r["dataset"] == dataset and r["retriever"] == retriever for r in rows):
                continue
            for i, (_, label) in enumerate(FIRST_STAGES):
                cells = []
                for metric in ("NDCG@3", "NDCG@10", "Recall@100"):
                    c = cell(dataset, retriever, label, metric)
                    d = "" if c["delta"] is None else f"{c['delta']:+.4f}{stars(c['p_bonferroni'])}"
                    cells += [fmt(c["mean"]), d, fmt_p(c["p_bonferroni"]) if i else ""]
                lines.append(f"| {rlabel if i == 0 else ''} | {label} | " + " | ".join(cells) + " |")
        lines.append("")
    md_path = os.path.join(args.output_dir, "table4_code_only_reranking.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"[save] {csv_path}\n[save] {md_path}")


if __name__ == "__main__":
    main()
