"""
Paired t-tests for Qwen2.5-Coder-7B pointwise reranking of the metadata+code
first stage: reranking with code only (baseline) vs. reranking with
code+metadata and with code+metadata+tags, for every retriever (E5, BGE-M3,
Jina-Code, BM25, CodeRankEmbed) on apps and synthetic-text2sql.

Bonferroni over the 2 comparisons per dataset x retriever x metric. Per-query
scores come from pytrec_eval (analysis/significance_testing.py). Recall@100 is
unchanged by reranking the top 100 (identical scores, no test).

Usage:
    PYTHONPATH=. python analysis/coder7b_rerank_input_significance.py
    -> analysis/significance/rerank_inputs_coder7b/{significance.csv,table.md}
"""

import argparse
import csv
import glob
import os
from typing import Dict, List, Optional

from analysis.significance_testing import load_qrels, load_run, paired_ttest, per_query_scores

METRICS = [("ndcg_cut_3", "NDCG@3"), ("ndcg_cut_10", "NDCG@10"), ("recall_100", "Recall@100")]
RERANK_SUFFIX = "_ida_pointwise_qwen-2.5-coder-7b-instruct_top100_tok8192_b*_reranked_results.json"
MODES = [("code_only", "Code only"), ("code_metadata", "Code + metadata"),
         ("code_metadata_tags", "Code + metadata + tags")]
BASELINE = "code_only"

# dataset -> (RERANK dir, code-only prompt dir,
#             {retriever: (code-only folder, metadata folder)})
DATASETS = {
    "apps": ("apps", "code_prompt", {
        "E5": ("e5_base", "e5-base"),
        "BGE-M3": ("bge_m3", "bge_m3"),
        "Jina-Code": ("jina_code", "jina_code"),
        "BM25": ("bm25", "bm25"),
        "CodeRankEmbed": ("coderankembed", "coderankembed"),
    }),
    "synthetic-text2sql": ("text2sql", "prompt_code", {
        "E5": ("e5-base", "e5-base"),
        "BGE-M3": ("bge-m3", "bge-m3"),
        "Jina-Code": ("jina_code", "jina_code"),
        "BM25": ("bm25", "bm25"),
        "CodeRankEmbed": ("coderankembed", "coderankembed"),
    }),
}


def one(pattern: str) -> Optional[str]:
    matches = sorted(glob.glob(pattern))
    return matches[0] if matches else None


def run_paths(dataset: str, retriever: str) -> Dict[str, Optional[str]]:
    rdir, cp_dir, retrievers = DATASETS[dataset]
    cp_name, meta_name = retrievers[retriever]
    base = f"RERANK/{rdir}"
    return {
        "code_only": one(f"{base}/{cp_dir}/{cp_name}/metadata_code/{dataset}_code_only{RERANK_SUFFIX}"),
        "code_metadata": one(f"{base}/retriever_metadata_code/{meta_name}/code_metadata/"
                             f"{dataset}_code_metadata{RERANK_SUFFIX}"),
        "code_metadata_tags": one(f"{base}/retriever_metadata_code/{meta_name}/code_metadata_tags/"
                                  f"{dataset}_code_metadata_tags{RERANK_SUFFIX}"),
    }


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
    parser.add_argument("--output_dir", default="analysis/significance/rerank_inputs_coder7b")
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    metric_keys = [m for m, _ in METRICS]

    rows: List[Dict] = []
    for dataset, (_, _, retrievers) in DATASETS.items():
        qrels = load_qrels(dataset)
        for retriever in retrievers:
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
                             "input": "Code only", "mean": base_mean, "delta": None, "t_stat": None,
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

    csv_path = os.path.join(args.output_dir, "significance.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    def cell(dataset, retriever, label, metric):
        return next(r for r in rows if r["dataset"] == dataset and r["retriever"] == retriever
                    and r["input"] == label and r["metric"] == metric)

    lines = ["# Qwen2.5-Coder-7B reranking: code+metadata(+tags) vs. code-only reranking", "",
             "Metadata+code first stage, top-100 reranked. Paired t-test over queries vs. code-only "
             "reranking; Bonferroni over the 2 comparisons per dataset x retriever x metric. "
             "* p<0.05, ** p<0.01, *** p<0.001. Recall@100 is unchanged by reranking.", ""]
    for dataset, (_, _, retrievers) in DATASETS.items():
        lines += [f"## {dataset}", "",
                  "| Retriever | Reranker input | NDCG@3 | Δ | p (Bonf.) | NDCG@10 | Δ | p (Bonf.) | Recall@100 |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        for retriever in retrievers:
            if not any(r["dataset"] == dataset and r["retriever"] == retriever for r in rows):
                continue
            for i, (_, label) in enumerate(MODES):
                n3 = cell(dataset, retriever, label, "NDCG@3")
                n10 = cell(dataset, retriever, label, "NDCG@10")
                r100 = cell(dataset, retriever, label, "Recall@100")
                d3 = "" if n3["delta"] is None else f"{n3['delta']:+.4f}{stars(n3['p_bonferroni'])}"
                d10 = "" if n10["delta"] is None else f"{n10['delta']:+.4f}{stars(n10['p_bonferroni'])}"
                lines.append(f"| {retriever if i == 0 else ''} | {label} | {fmt(n3['mean'])} | {d3} | "
                             f"{fmt_p(n3['p_bonferroni']) if i else ''} | {fmt(n10['mean'])} | {d10} | "
                             f"{fmt_p(n10['p_bonferroni']) if i else ''} | {fmt(r100['mean'])} |")
        lines.append("")
    md_path = os.path.join(args.output_dir, "table.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"[save] {csv_path}\n[save] {md_path}")


if __name__ == "__main__":
    main()
