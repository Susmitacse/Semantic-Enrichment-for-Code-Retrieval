"""
Summarize the single-field-group retrieval ablation
(scripts/run_field_ablation.sh) next to the existing reference runs
(code_only / metadata_only / metadata_plus_code) for all 4 retrievers.

Writes, under analysis/field_ablation/:
  field_ablation_metrics.csv       long format: dataset, retriever, representation, metric, value
  field_ablation_tables.md         one NDCG@10 / Recall@100 / Recall@1000 table per dataset
  field_ablation_significance.csv  paired t-test of every run vs. code_only and
                                   vs. the full-metadata counterpart (field alone
                                   vs. metadata_only, field+code vs.
                                   metadata_plus_code), Bonferroni per
                                   (dataset, retriever)

Usage:
    python analysis/summarize_field_ablation.py [--no_significance]
"""

import argparse
import csv
import json
import os
from typing import Any, Dict, List

from analysis.significance_testing import (
    bonferroni_correct,
    load_qrels,
    load_run,
    paired_ttest,
    per_query_scores,
)

ABLATION_ROOT = "retrieval_results/field_ablation"
OUTPUT_DIR = "analysis/field_ablation"

FIELD_GROUPS = {
    "apps": ["what_it_does", "input_output", "query_variants", "tags"],
    "synthetic-text2sql": ["what_it_does", "query_variants", "database_elements", "operation_tags"],
}

# retriever -> (encoder filename suffix, {dataset: reference-run folder})
RETRIEVERS = {
    "e5-base": ("intfloat__e5-base-v2", {
        "apps": "retrieval_results/apps/e5-base",
        "synthetic-text2sql": "retrieval_results/synthetic-text2sql/dense",
    }),
    "jina-0.5": ("jinaai__jina-code-embeddings-0.5b", {
        "apps": "retrieval_results/apps/jina-0.5",
        "synthetic-text2sql": "retrieval_results/synthetic-text2sql/jina-0.5",
    }),
    "bge-m3": ("BAAI__bge-m3", {
        "apps": "retrieval_results/apps/bge-m3",
        "synthetic-text2sql": "retrieval_results/synthetic-text2sql/dense_bge_m3",
    }),
    "sfr-code-400m": ("Salesforce__SFR-Embedding-Code-400M_R", {
        "apps": "retrieval_results/apps/sfr-code-400m",
        "synthetic-text2sql": "retrieval_results/synthetic-text2sql/sfr-code-400m",
    }),
    "coderankembed": ("nomic-ai__CodeRankEmbed", {
        "apps": "retrieval_results/apps/coderankembed",
        "synthetic-text2sql": "retrieval_results/synthetic-text2sql/coderankembed",
    }),
    "sparse": ("intfloat__e5-base-v2", {
        "apps": "retrieval_results/apps/sparse",
        "synthetic-text2sql": "retrieval_results/synthetic-text2sql/sparse",
    }),
}

REFERENCE_MODES = ["code_only", "metadata_only", "metadata_plus_code"]
METRICS = [("NDCG", "NDCG@10"), ("Recall", "Recall@100"), ("Recall", "Recall@1000")]


def run_paths(dataset: str, retriever: str, mode: str) -> Dict[str, str]:
    model, ref_dirs = RETRIEVERS[retriever]
    folder = ref_dirs[dataset] if mode in REFERENCE_MODES else os.path.join(ABLATION_ROOT, dataset, retriever)
    prefix = os.path.join(folder, f"{dataset}_{mode}_{model}")
    return {"metrics": prefix + "_metrics.json", "ranked": prefix + "_ranked_results.json"}


def modes_for(dataset: str) -> List[str]:
    modes = list(REFERENCE_MODES)
    modes += [f"field_{g}_only" for g in FIELD_GROUPS[dataset]]
    modes += [f"field_{g}_plus_code" for g in FIELD_GROUPS[dataset]]
    return modes


def collect_metrics() -> List[Dict[str, Any]]:
    rows = []
    for dataset in FIELD_GROUPS:
        for retriever in RETRIEVERS:
            for mode in modes_for(dataset):
                path = run_paths(dataset, retriever, mode)["metrics"]
                if not os.path.exists(path):
                    continue
                with open(path, "r", encoding="utf-8") as f:
                    m = json.load(f)
                for group, key in METRICS:
                    rows.append({
                        "dataset": dataset, "retriever": retriever, "representation": mode,
                        "metric": key, "value": m[group][key],
                    })
    return rows


def write_tables(rows: List[Dict[str, Any]], path: str) -> None:
    lookup = {(r["dataset"], r["retriever"], r["representation"], r["metric"]): r["value"] for r in rows}
    lines = ["# Single-field-group retrieval ablation", ""]
    for dataset in FIELD_GROUPS:
        for metric in ["NDCG@10", "Recall@100", "Recall@1000"]:
            lines += [f"## {dataset} -- {metric}", ""]
            lines.append("| representation | " + " | ".join(RETRIEVERS) + " |")
            lines.append("|---|" + "---|" * len(RETRIEVERS))
            for mode in modes_for(dataset):
                vals = [lookup.get((dataset, r, mode, metric)) for r in RETRIEVERS]
                cells = [f"{100 * v:.2f}" if v is not None else "--" for v in vals]
                lines.append(f"| {mode} | " + " | ".join(cells) + " |")
            lines.append("")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def significance(metrics: List[str]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for dataset in FIELD_GROUPS:
        qrels = load_qrels(dataset)
        for retriever in RETRIEVERS:
            cache: Dict[str, Any] = {}

            def scores(mode: str):
                path = run_paths(dataset, retriever, mode)["ranked"]
                if not os.path.exists(path):
                    return None
                if mode not in cache:
                    cache[mode] = per_query_scores(load_run(path), qrels, metrics)
                return cache[mode]

            rows = []
            for group in FIELD_GROUPS[dataset]:
                for kind, full in [("only", "metadata_only"), ("plus_code", "metadata_plus_code")]:
                    mode = f"field_{group}_{kind}"
                    run = scores(mode)
                    if run is None:
                        continue
                    for baseline in ["code_only", full]:
                        base = scores(baseline)
                        if base is None:
                            continue
                        for metric in metrics:
                            res = paired_ttest(base[metric], run[metric])
                            rows.append({
                                "dataset": dataset, "retriever": retriever,
                                "representation": mode, "baseline": baseline, "metric": metric,
                                "n_paired_queries": res["n_pairs"],
                                "mean": round(res["comparison_mean"], 5),
                                "baseline_mean": round(res["baseline_mean"], 5),
                                "delta": round(res["comparison_mean"] - res["baseline_mean"], 5),
                                "t_stat": round(res["t_stat"], 5),
                                "p_value_raw": res["p_value"],
                            })
            corrected = bonferroni_correct([r["p_value_raw"] for r in rows])
            for r, p in zip(rows, corrected):
                r["n_comparisons_in_family"] = len(rows)
                r["p_value_bonferroni"] = round(p, 6)
                r["significant_at_0.05"] = bool(p < 0.05)
                r["p_value_raw"] = round(r["p_value_raw"], 6)
            out += rows
    return out


def save_csv(rows: List[Dict[str, Any]], path: str) -> None:
    if not rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default=OUTPUT_DIR)
    parser.add_argument("--no_significance", action="store_true")
    parser.add_argument("--metrics", nargs="+", default=["ndcg_cut_10", "recall_100"])
    args = parser.parse_args()

    rows = collect_metrics()
    save_csv(rows, os.path.join(args.output_dir, "field_ablation_metrics.csv"))
    tables_path = os.path.join(args.output_dir, "field_ablation_tables.md")
    write_tables(rows, tables_path)
    print(open(tables_path, encoding="utf-8").read())

    if not args.no_significance:
        sig_path = os.path.join(args.output_dir, "field_ablation_significance.csv")
        save_csv(significance(args.metrics), sig_path)
        print(f"[save] {sig_path}")


if __name__ == "__main__":
    main()
