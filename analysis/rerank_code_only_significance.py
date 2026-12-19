"""
Code-only reranking with different first-stage retrieval strategies
(RERANK/<dataset>/code_prompt/<retriever>/<first stage>/): the reranker always
sees only the code; the first stage that supplies its top-100 varies.

Per (dataset, retriever): paired t-test of each first stage vs. code retrieval
(Bonferroni over methods x metrics of that retriever). delta = method - code.

Usage:
    PYTHONPATH=. python analysis/rerank_code_only_significance.py
    -> analysis/significance/rerank_code_only/reranking_significance.csv
"""

import argparse
import os

from analysis.code_only_baseline_significance import RERANK_RETRIEVERS, save_csv, test_group
from analysis.proposed_method_significance import rerank_path
from analysis.significance_testing import load_qrels

FIRST_STAGES = [
    ("retr:metadata_code + rerank:code", "metadata_code"),
    ("retr:metadata_tags_code + rerank:code", "metadata_tags_code"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--output_dir", default="analysis/significance/rerank_code_only")
    parser.add_argument("--datasets", nargs="+", default=["apps", "synthetic-text2sql"])
    parser.add_argument("--metrics", nargs="+", default=["ndcg_cut_3", "ndcg_cut_10"])
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    rows = []
    for dataset in args.datasets:
        qrels = load_qrels(dataset)
        cache = {}
        for retriever in RERANK_RETRIEVERS:
            group = {
                "setting": retriever,
                "baseline": ("retr:code + rerank:code",
                             rerank_path(dataset, retriever, "code_prompt", "code", "code_only")),
                "methods": [(label, rerank_path(dataset, retriever, "code_prompt", fs, "code_only"))
                            for label, fs in FIRST_STAGES],
            }
            rows += test_group(dataset, "reranking", group, args.metrics, qrels, cache)

    path = os.path.join(args.output_dir, "reranking_significance.csv")
    save_csv(rows, path)
    print(f"[save] {path}")


if __name__ == "__main__":
    main()
