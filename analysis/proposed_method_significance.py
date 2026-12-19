"""
Paired t-tests for the proposed methods against every alternative, per
(dataset, retriever):

  - retrieval: proposed = metadata_plus_code first-stage retrieval, vs.
    code_only / metadata_only / metadata_only_with_tags /
    metadata_plus_code_with_tags (same retriever).
  - reranking: proposed = metadata_plus_code retrieval + code_metadata_tags
    reranking (reranker sees code + metadata + tags), vs.
      code retrieval + code-only reranking         (plain code pipeline)
      metadata_plus_code retrieval + code-only reranking
      metadata_plus_code_with_tags retrieval + code-only reranking
      metadata_plus_code retrieval + code_metadata reranking (no tags)
      metadata_plus_code retrieval, no reranking

Same methodology as analysis/significance_testing.py (per-query scores via
pytrec_eval from the saved run files, scipy paired t-test, Bonferroni over
every row in one (dataset, retriever, stage) family). delta = proposed -
alternative, so a positive t_stat means the proposed method is better.

Usage:
    python analysis/proposed_method_significance.py
    -> analysis/significance/proposed_method/{retrieval,reranking}_significance.csv
"""

import argparse
import csv
import os
from typing import Any, Dict, List, Optional

from analysis.significance_testing import (
    bonferroni_correct,
    load_qrels,
    load_run,
    paired_ttest,
    per_query_scores,
)

DATASETS = {
    "apps": {"rerank_dir": "RERANK/apps", "code_prompt": "code_prompt"},
    "synthetic-text2sql": {"rerank_dir": "RERANK/text2sql", "code_prompt": "prompt_code"},
}

# retriever -> {dataset: (first-stage folder, embed-model suffix, RERANK folder name)}
RETRIEVERS = {
    "e5-base": {
        "apps": ("retrieval_results/apps/e5-base", "intfloat__e5-base-v2", "e5_base", "e5-base"),
        "synthetic-text2sql": ("retrieval_results/synthetic-text2sql/dense", "intfloat__e5-base-v2", "e5-base", "e5-base"),
    },
    "bge-m3": {
        "apps": ("retrieval_results/apps/bge-m3", "BAAI__bge-m3", "bge_m3", "bge_m3"),
        "synthetic-text2sql": ("retrieval_results/synthetic-text2sql/dense_bge_m3", "BAAI__bge-m3", "bge-m3", "bge-m3"),
    },
    "jina-code-0.5b": {
        "apps": ("retrieval_results/apps/jina-0.5", "jinaai__jina-code-embeddings-0.5b", "jina_code", "jina_code"),
        "synthetic-text2sql": ("retrieval_results/synthetic-text2sql/jina-0.5", "jinaai__jina-code-embeddings-0.5b", "jina_code", "jina_code"),
    },
    "bm25": {
        # BM25 runs carry the (unused) default encoder name in their filenames.
        "apps": ("retrieval_results/apps/sparse", "intfloat__e5-base-v2", "bm25", "bm25"),
        "synthetic-text2sql": ("retrieval_results/synthetic-text2sql/sparse", "intfloat__e5-base-v2", "bm25", "bm25"),
    },
}

RETRIEVAL_PROPOSED = "metadata_plus_code"
RETRIEVAL_ALTERNATIVES = [
    "code_only",
    "metadata_only",
    "metadata_only_with_tags",
    "metadata_plus_code_with_tags",
]

RERANK_FILE_SUFFIX = "ida_pointwise_qwen-2.5-coder-7b-instruct_top100_tok8192_b100_reranked_results.json"


def first_stage_path(dataset: str, retriever: str, mode: str) -> str:
    folder, model, _, _ = RETRIEVERS[retriever][dataset]
    return os.path.join(folder, f"{dataset}_{mode}_{model}_ranked_results.json")


def rerank_path(dataset: str, retriever: str, group: str, first_stage: str, rerank_mode: str) -> str:
    _, _, code_prompt_name, meta_name = RETRIEVERS[retriever][dataset]
    cfg = DATASETS[dataset]
    retr_dir = code_prompt_name if group == "code_prompt" else meta_name
    group_dir = cfg["code_prompt"] if group == "code_prompt" else "retriever_metadata_code"
    base = os.path.join(cfg["rerank_dir"], group_dir, retr_dir, first_stage)
    path = os.path.join(base, f"{dataset}_{rerank_mode}_{RERANK_FILE_SUFFIX}")
    if not os.path.exists(path) and first_stage == "metadata_tags_code":
        # e5-base apps folder is spelled metadata_tag_code
        alt = os.path.join(os.path.dirname(base), "metadata_tag_code", os.path.basename(path))
        if os.path.exists(alt):
            return alt
    return path


def retrieval_family(dataset: str, retriever: str):
    proposed = {"label": "retr:metadata_code", "path": first_stage_path(dataset, retriever, RETRIEVAL_PROPOSED)}
    alternatives = [
        {"label": f"retr:{mode}", "path": first_stage_path(dataset, retriever, mode)}
        for mode in RETRIEVAL_ALTERNATIVES
    ]
    return proposed, alternatives


def reranking_family(dataset: str, retriever: str):
    proposed = {
        "label": "retr:metadata_code + rerank:code_metadata_tags",
        "path": rerank_path(dataset, retriever, "meta", "code_metadata_tags", "code_metadata_tags"),
    }
    alternatives = [
        {"label": "retr:code + rerank:code",
         "path": rerank_path(dataset, retriever, "code_prompt", "code", "code_only")},
        {"label": "retr:metadata_code + rerank:code",
         "path": rerank_path(dataset, retriever, "code_prompt", "metadata_code", "code_only")},
        {"label": "retr:metadata_tags_code + rerank:code",
         "path": rerank_path(dataset, retriever, "code_prompt", "metadata_tags_code", "code_only")},
        {"label": "retr:metadata_code + rerank:code_metadata",
         "path": rerank_path(dataset, retriever, "meta", "code_metadata", "code_metadata")},
        {"label": "retr:metadata_code (no rerank)",
         "path": first_stage_path(dataset, retriever, RETRIEVAL_PROPOSED)},
    ]
    return proposed, alternatives


def test_family(
    dataset: str,
    retriever: str,
    stage: str,
    proposed: Dict[str, str],
    alternatives: List[Dict[str, str]],
    metrics: List[str],
    qrels: Dict[str, Dict[str, int]],
    score_cache: Dict[str, Dict[str, Dict[str, float]]],
) -> List[Dict[str, Any]]:
    def scores(path: str) -> Optional[Dict[str, Dict[str, float]]]:
        if not os.path.exists(path):
            print(f"[skip] missing run file: {path}")
            return None
        if path not in score_cache:
            score_cache[path] = per_query_scores(load_run(path), qrels, metrics)
        return score_cache[path]

    proposed_scores = scores(proposed["path"])
    if proposed_scores is None:
        return []

    rows: List[Dict[str, Any]] = []
    for alt in alternatives:
        alt_scores = scores(alt["path"])
        if alt_scores is None:
            continue
        for metric in metrics:
            # baseline = alternative, comparison = proposed -> delta = proposed - alternative
            result = paired_ttest(alt_scores[metric], proposed_scores[metric])
            rows.append({
                "dataset": dataset,
                "retriever": retriever,
                "stage": stage,
                "proposed": proposed["label"],
                "alternative": alt["label"],
                "metric": metric,
                "n_paired_queries": result["n_pairs"],
                "proposed_mean": round(result["comparison_mean"], 5),
                "alternative_mean": round(result["baseline_mean"], 5),
                "delta": round(result["comparison_mean"] - result["baseline_mean"], 5),
                "t_stat": round(result["t_stat"], 5),
                "p_value_raw": result["p_value"],
                "proposed_path": proposed["path"],
                "alternative_path": alt["path"],
            })

    corrected = bonferroni_correct([row["p_value_raw"] for row in rows])
    for row, p_corrected in zip(rows, corrected):
        row["n_comparisons_in_family"] = len(rows)
        row["p_value_bonferroni"] = round(p_corrected, 6)
        row["significant_at_0.05"] = bool(p_corrected < 0.05)
        row["p_value_raw"] = round(row["p_value_raw"], 6)
    return rows


FIELDNAMES = [
    "dataset", "retriever", "stage", "proposed", "alternative", "metric",
    "n_paired_queries", "proposed_mean", "alternative_mean", "delta", "t_stat",
    "p_value_raw", "n_comparisons_in_family", "p_value_bonferroni",
    "significant_at_0.05", "proposed_path", "alternative_path",
]


def save_csv(rows: List[Dict[str, Any]], path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--output_dir", default="analysis/significance/proposed_method")
    parser.add_argument("--retrieval_metrics", nargs="+", default=["ndcg_cut_10", "ndcg_cut_1", "recall_100"])
    parser.add_argument("--reranking_metrics", nargs="+", default=["ndcg_cut_10", "ndcg_cut_1"])
    args = parser.parse_args()

    retrieval_rows: List[Dict[str, Any]] = []
    reranking_rows: List[Dict[str, Any]] = []

    for dataset in DATASETS:
        qrels = load_qrels(dataset)
        score_cache: Dict[str, Dict[str, Dict[str, float]]] = {}
        for retriever in RETRIEVERS:
            proposed, alts = retrieval_family(dataset, retriever)
            retrieval_rows += test_family(dataset, retriever, "retrieval", proposed, alts,
                                          args.retrieval_metrics, qrels, score_cache)
            proposed, alts = reranking_family(dataset, retriever)
            reranking_rows += test_family(dataset, retriever, "reranking", proposed, alts,
                                          args.reranking_metrics, qrels, score_cache)

    for name, rows in [("retrieval", retrieval_rows), ("reranking", reranking_rows)]:
        path = os.path.join(args.output_dir, f"{name}_significance.csv")
        save_csv(rows, path)
        print(f"\n[save] {path}")
        for row in rows:
            flag = "*" if row["significant_at_0.05"] else " "
            print(
                f"{flag} {row['dataset']:18s} {row['retriever']:14s} {row['metric']:11s} "
                f"vs {row['alternative']:42s} {row['proposed_mean']:.4f} vs {row['alternative_mean']:.4f} "
                f"delta={row['delta']:+.4f} t={row['t_stat']:+.2f} p_bonf={row['p_value_bonferroni']:.2g}"
            )


if __name__ == "__main__":
    main()
