"""
Paired t-tests of every saved retrieval / reranking run against its code-only
baseline.

Runs are organized into groups: one group = one experimental setting (dataset
+ retriever, or dataset + reranking run family) with one code-only baseline and
every method run in that same setting.

Retrieval (baseline: code_only first-stage retrieval with the same retriever):
  - apps / synthetic-text2sql x {e5-base, bge-m3, jina-0.5, bm25}: the metadata
    representations, the rrf/ fusion runs and the single-field ablation runs.
  - synthetic-text2sql rrf_dense_sparse, and codefeedback-mt / codefeedback-st /
    stackoverflow-qa x {dense, sparse, rrf_dense_sparse, jina-0.5, sparse/pyterrier}
    (rrf_dense / rrf_sparse runs are tested against dense / sparse code_only).
Reranking (baseline: the code-only reranking run of the same family):
  - RERANK/ (final 4-retriever runs): baseline = code retrieval + code-only
    reranking.
  - reranking_results/: every earlier pointwise / listwise / final run family.

Methodology as in analysis/significance_testing.py: per-query pytrec_eval
scores from the saved run files, scipy paired t-test on the shared query ids,
Bonferroni over every row (methods x metrics) of one group. delta = method -
baseline, so a positive t_stat means the method beats code-only.

Usage:
    PYTHONPATH=. python analysis/code_only_baseline_significance.py
    -> analysis/significance/vs_code_only/{retrieval,reranking}_significance.csv
       analysis/significance/vs_code_only/tables.md
"""

import argparse
import csv
import glob
import os
import re
from typing import Any, Dict, List, Optional, Tuple

from analysis.proposed_method_significance import rerank_path
from analysis.significance_testing import load_qrels, load_run, paired_ttest, per_query_scores

RR = "retrieval_results"
RS = "reranking_results"

# (retriever label, [dirs searched for runs; the first one holds code_only])
MAIN_RETRIEVERS = {
    "apps": [
        ("e5-base", [f"{RR}/apps/e5-base", f"{RR}/apps/rrf/e5-base", f"{RR}/field_ablation/apps/e5-base"]),
        ("bge-m3", [f"{RR}/apps/bge-m3", f"{RR}/apps/rrf/bge-m3", f"{RR}/field_ablation/apps/bge-m3"]),
        ("jina-code-0.5b", [f"{RR}/apps/jina-0.5", f"{RR}/apps/rrf/jina-0.5", f"{RR}/field_ablation/apps/jina-0.5"]),
        ("bm25", [f"{RR}/apps/sparse", f"{RR}/apps/rrf/sparse", f"{RR}/field_ablation/apps/sparse"]),
        ("sfr-code-400m", [f"{RR}/apps/sfr-code-400m", f"{RR}/apps/rrf/sfr-code-400m",
                           f"{RR}/field_ablation/apps/sfr-code-400m"]),
        ("coderankembed", [f"{RR}/apps/coderankembed", f"{RR}/apps/rrf/coderankembed",
                           f"{RR}/field_ablation/apps/coderankembed"]),
    ],
    "synthetic-text2sql": [
        ("e5-base", [f"{RR}/synthetic-text2sql/dense", f"{RR}/synthetic-text2sql/rrf/e5-base",
                     f"{RR}/field_ablation/synthetic-text2sql/e5-base"]),
        ("bge-m3", [f"{RR}/synthetic-text2sql/dense_bge_m3", f"{RR}/synthetic-text2sql/rrf/bge-m3",
                    f"{RR}/field_ablation/synthetic-text2sql/bge-m3"]),
        ("jina-code-0.5b", [f"{RR}/synthetic-text2sql/jina-0.5", f"{RR}/synthetic-text2sql/rrf/jina-0.5",
                            f"{RR}/field_ablation/synthetic-text2sql/jina-0.5"]),
        ("bm25", [f"{RR}/synthetic-text2sql/sparse", f"{RR}/synthetic-text2sql/rrf/sparse",
                  f"{RR}/field_ablation/synthetic-text2sql/sparse"]),
        ("sfr-code-400m", [f"{RR}/synthetic-text2sql/sfr-code-400m", f"{RR}/synthetic-text2sql/rrf/sfr-code-400m",
                           f"{RR}/field_ablation/synthetic-text2sql/sfr-code-400m"]),
        ("coderankembed", [f"{RR}/synthetic-text2sql/coderankembed", f"{RR}/synthetic-text2sql/rrf/coderankembed",
                           f"{RR}/field_ablation/synthetic-text2sql/coderankembed"]),
        ("rrf dense+sparse", [f"{RR}/synthetic-text2sql/rrf_dense_sparse"]),
    ],
}
for _ds in ["codefeedback-mt", "codefeedback-st", "stackoverflow-qa"]:
    MAIN_RETRIEVERS[_ds] = [
        ("e5-base", [f"{RR}/{_ds}/dense", f"{RR}/{_ds}/rrf_dense"]),
        ("bm25", [f"{RR}/{_ds}/sparse", f"{RR}/{_ds}/rrf_sparse"]),
        ("rrf dense+sparse", [f"{RR}/{_ds}/rrf_dense_sparse"]),
        ("jina-code-0.5b", [f"{RR}/{_ds}/jina-0.5"]),
        ("bm25 (pyterrier)", [f"{RR}/{_ds}/sparse/pyterrier"]),
    ]

RERANK_RETRIEVERS = ["e5-base", "bge-m3", "jina-code-0.5b", "bm25"]
RERANK_CANONICAL = {
    # label -> (group, first-stage folder, rerank mode) for rerank_path()
    "retr:metadata_code + rerank:code": ("code_prompt", "metadata_code", "code_only"),
    "retr:metadata_tags_code + rerank:code": ("code_prompt", "metadata_tags_code", "code_only"),
    "retr:metadata_code + rerank:code_metadata": ("meta", "code_metadata", "code_metadata"),
    "retr:metadata_code + rerank:code_metadata_tags": ("meta", "code_metadata_tags", "code_metadata_tags"),
}

METRIC_LABELS = {"ndcg_cut_10": "NDCG@10", "ndcg_cut_1": "NDCG@1", "recall_100": "Recall@100",
                 "recall_1000": "Recall@1000"}

FIELDNAMES = [
    "dataset", "stage", "setting", "baseline", "method", "metric",
    "n_paired_queries", "method_mean", "baseline_mean", "delta", "t_stat",
    "p_value_raw", "n_comparisons_in_family", "p_value_bonferroni",
    "significant_at_0.05", "stars", "method_path", "baseline_path",
]

Run = Tuple[str, str]  # (label, path)


def one(pattern: str) -> Optional[str]:
    hits = sorted(glob.glob(pattern))
    return hits[0] if hits else None


def mode_of(path: str, dataset: str) -> str:
    name = os.path.basename(path)[len(dataset) + 1:-len("_ranked_results.json")]
    return re.sub(r"_[A-Za-z0-9.-]+__[A-Za-z0-9._-]+$", "", name)


def retrieval_groups(dataset: str) -> List[Dict[str, Any]]:
    groups = []
    for setting, dirs in MAIN_RETRIEVERS[dataset]:
        runs: List[Run] = []
        for d in dirs:
            for p in sorted(glob.glob(os.path.join(d, f"{dataset}_*_ranked_results.json"))):
                runs.append((mode_of(p, dataset), p))
        base = [r for r in runs if r[0] == "code_only" and os.path.dirname(r[1]) == dirs[0]]
        methods = [r for r in runs if r[0] != "code_only"]
        if base and methods:
            groups.append({"setting": setting, "baseline": base[0], "methods": methods})
    return groups


def reranking_groups(dataset: str) -> List[Dict[str, Any]]:
    groups = []
    if dataset in ("apps", "synthetic-text2sql"):
        for r in RERANK_RETRIEVERS:
            groups.append({
                "setting": f"RERANK final / {r}",
                "baseline": ("retr:code + rerank:code", rerank_path(dataset, r, "code_prompt", "code", "code_only")),
                "methods": [(label, rerank_path(dataset, r, *spec)) for label, spec in RERANK_CANONICAL.items()],
            })

    pw = f"{RS}/llm_pointwise"
    # Earlier pointwise IDA runs (dense e5 first stage), one per dataset; the
    # *_w_tags folder holds the metadata_plus_code + tags reranking of the same family.
    ds_tags = "synthetic-test2sql" if dataset == "synthetic-text2sql" else dataset  # filename typo on disk
    groups.append({
        "setting": "pointwise IDA (dense e5)",
        "baseline": ("rerank:code_only", one(f"{pw}/{dataset}/ida_api/{dataset}_dense_code_only_*reranked_results.json")),
        "methods": [
            ("rerank:metadata_only", one(f"{pw}/{dataset}/ida_api/{dataset}_dense_metadata_only_*reranked_results.json")),
            ("rerank:metadata_plus_code", one(f"{pw}/{dataset}/ida_api/{dataset}_dense_metadata_plus_code_*reranked_results.json")),
            ("rerank:metadata_plus_code + tags", one(f"{pw}/{dataset}_w_tags/ida_api/{ds_tags}_dense_metadata_plus_code_*_metadata_tags_reranked_results.json")),
        ] + ([("rerank:metadata_plus_code (dense/ rerun)", one(f"{pw}/apps/dense/apps_dense_metadata_plus_code_pointwise_ida_api_reranked_results.json"))]
             if dataset == "apps" else []),
    })

    if dataset == "apps":
        for setting, folder, pattern in [
            ("pointwise top3 b8 (dense e5)", f"{pw}/apps/dense", "apps_dense_{m}_pointwise_top3_b8_reranked_results.json"),
            ("pointwise local HF tok8192", f"{pw}/apps/final_result", "apps_{m}_llm_pointwise_Qwen__*_reranked_results.json"),
            ("listwise (dense e5)", f"{RS}/llm_listwise/apps/dense", "apps_dense_{m}_listwise_reranked_results.json"),
        ]:
            groups.append({
                "setting": setting,
                "baseline": ("rerank:code_only", one(os.path.join(folder, pattern.format(m="code_only")))),
                "methods": [(f"rerank:{m}", one(os.path.join(folder, pattern.format(m=m))))
                            for m in ["metadata_only", "metadata_plus_code"]],
            })
        groups.append({
            "setting": "final / dense e5 (ida b8)",
            "baseline": ("rerank:code", one(f"{RS}/final/apps/dense/apps_dense_code_ida_api_b8_reranked_results.json")),
            "methods": [
                ("rerank:metadata_plus_code", one(f"{RS}/final/apps/dense/apps_dense_metadata_plus_code_ida_api_b8_reranked_results.json")),
                ("rrf retr + rerank:metadata_code", one(f"{RS}/final/apps/dense/apps_rrf_metadata_code_ida_api_b8_reranked_results.json")),
            ],
        })

    final = f"{RS}/final/{dataset}"
    if not os.path.isdir(final):
        return groups
    for sub in ["sparse"] + (["dense"] if dataset == "synthetic-text2sql" else []):
        methods = [("rerank:metadata_plus_code", one(f"{final}/{sub}/{dataset}_metadata_plus_code_*_reranked_results.json"))]
        if sub == "dense":
            methods.append(("rrf_dense retr + rerank:metadata_plus_code",
                            one(f"{final}/rrf_dense/{dataset}_metadata_plus_code_*_reranked_results.json")))
        groups.append({
            "setting": f"final / {sub} (tok32768 b300)",
            "baseline": ("rerank:code_only", one(f"{final}/{sub}/{dataset}_code_only_*_reranked_results.json")),
            "methods": methods,
        })
    return groups


def stars(p: float) -> str:
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def test_group(dataset, stage, group, metrics, qrels, cache) -> List[Dict[str, Any]]:
    def scores(path: Optional[str]):
        if not path or not os.path.exists(path):
            return None
        if path not in cache:
            cache[path] = per_query_scores(load_run(path), qrels, metrics)
        return cache[path]

    base_label, base_path = group["baseline"]
    base = scores(base_path)
    if base is None:
        print(f"[skip] {dataset} {stage} {group['setting']}: missing baseline {base_path}")
        return []

    rows = []
    for label, path in group["methods"]:
        s = scores(path)
        if s is None:
            print(f"[skip] {dataset} {stage} {group['setting']}: missing {label} ({path})")
            continue
        for metric in metrics:
            res = paired_ttest(base[metric], s[metric])
            rows.append({
                "dataset": dataset, "stage": stage, "setting": group["setting"],
                "baseline": base_label, "method": label, "metric": metric,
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
        row["n_comparisons_in_family"] = n
        row["p_value_bonferroni"] = round(p, 6)
        row["significant_at_0.05"] = bool(p < 0.05)
        row["stars"] = stars(p)
        row["p_value_raw"] = round(row["p_value_raw"], 6)
    return rows


def save_csv(rows: List[Dict[str, Any]], path: str) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def markdown_tables(rows: List[Dict[str, Any]], stage: str, metrics: List[str]) -> str:
    out = []
    for dataset in dict.fromkeys(r["dataset"] for r in rows):
        sub = [r for r in rows if r["dataset"] == dataset]
        out.append(f"### {stage} -- {dataset}\n")
        out.append("| setting | method | N | " + " | ".join(METRIC_LABELS.get(m, m) for m in metrics) + " |")
        out.append("|---|---|---:|" + "---:|" * len(metrics))
        for setting in dict.fromkeys(r["setting"] for r in sub):
            grp = [r for r in sub if r["setting"] == setting]
            base = {r["metric"]: r["baseline_mean"] for r in grp}
            out.append(f"| {setting} | {grp[0]['baseline']} *(baseline)* | {grp[0]['n_paired_queries']} | "
                       + " | ".join(f"{base[m]:.4f}" if m in base else "--" for m in metrics) + " |")
            for method in dict.fromkeys(r["method"] for r in grp):
                by_m = {r["metric"]: r for r in grp if r["method"] == method}
                cells = [f"{by_m[m]['method_mean']:.4f}{by_m[m]['stars']} ({by_m[m]['delta']:+.4f})"
                         if m in by_m else "--" for m in metrics]
                n = next(iter(by_m.values()))["n_paired_queries"]
                out.append(f"| {setting} | {method} | {n} | " + " | ".join(cells) + " |")
        out.append("")
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--output_dir", default="analysis/significance/vs_code_only")
    parser.add_argument("--datasets", nargs="+", default=list(MAIN_RETRIEVERS))
    parser.add_argument("--retrieval_methods", nargs="+", default=None,
                        help="only test these retrieval methods (e.g. metadata_plus_code); default: all")
    parser.add_argument("--retrievers", nargs="+", default=None,
                        help="only these retrieval settings (e.g. e5-base bm25); default: all")
    parser.add_argument("--skip_reranking", action="store_true")
    parser.add_argument("--retrieval_metrics", nargs="+", default=["ndcg_cut_10", "recall_100", "recall_1000"])
    parser.add_argument("--reranking_metrics", nargs="+", default=["ndcg_cut_10", "ndcg_cut_1"])
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    retr: List[Dict[str, Any]] = []
    rerank: List[Dict[str, Any]] = []
    for dataset in args.datasets:
        print(f"[run] {dataset}: loading qrels")
        qrels = load_qrels(dataset)
        cache: Dict[str, Any] = {}
        for group in retrieval_groups(dataset):
            if args.retrievers and group["setting"] not in args.retrievers:
                continue
            if args.retrieval_methods:
                group["methods"] = [m for m in group["methods"] if m[0] in args.retrieval_methods]
                if not group["methods"]:
                    continue
            retr += test_group(dataset, "retrieval", group, args.retrieval_metrics, qrels, cache)
        cache = {}
        for group in ([] if args.skip_reranking else reranking_groups(dataset)):
            rerank += test_group(dataset, "reranking", group, args.reranking_metrics, qrels, cache)

    save_csv(retr, os.path.join(args.output_dir, "retrieval_significance.csv"))
    save_csv(rerank, os.path.join(args.output_dir, "reranking_significance.csv"))

    md = [
        "# Significance vs. code-only baseline (all saved runs)\n",
        "Paired t-test on shared query ids; Bonferroni-corrected within each setting "
        "(every method x metric row of that setting). Cells: method mean (delta vs. the "
        "setting's code-only baseline). Stars: * p<.05, ** p<.01, *** p<.001 (corrected); "
        "no star = not significant. A starred negative delta is a significant *drop*.\n",
        "## Retrieval (baseline: code_only retrieval, same retriever)\n",
        markdown_tables(retr, "Retrieval", args.retrieval_metrics),
        "## Reranking (baseline: code-only reranking of the same run family)\n",
        markdown_tables(rerank, "Reranking", args.reranking_metrics),
    ]
    path = os.path.join(args.output_dir, "tables.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print(f"[save] {args.output_dir}/{{retrieval,reranking}}_significance.csv, {path}")


if __name__ == "__main__":
    main()
