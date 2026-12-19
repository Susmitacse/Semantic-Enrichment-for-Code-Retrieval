"""
Where the experiment scripts write their runs, in one place.

    runs/retrieval/<dataset>/<retriever>/<dataset>_<mode>_<model>_ranked_results.json
    runs/reranking/<dataset>/<retriever>/<first_stage>/<dataset>_<mode>_..._reranked_results.json

scripts/run_retrieval.sh and scripts/run_reranking.sh write this layout; every
analysis script reads it through the helpers below.
"""

import glob
import os
from typing import Optional

RUNS_DIR = os.environ.get("RUNS_DIR", "runs")

DATASETS = ["apps", "synthetic-text2sql"]

# (folder name, label in tables/figures)
RETRIEVERS = [
    ("e5-base", "E5-Base"),
    ("bge-m3", "BGE-M3"),
    ("jina-code", "Jina-Code"),
    ("coderankembed", "CodeRankEmbed"),
    ("bm25", "BM25"),
]

# first-stage folder name -> retrieval mode it was reranked from
FIRST_STAGES = {
    "code": "code_only",
    "metadata_code": "metadata_plus_code",
    "metadata_tags_code": "metadata_plus_code_with_tags",
}


def _one(folder: str, prefix: str, suffix: str, rest_ok) -> Optional[str]:
    """The file <prefix><rest><suffix> in folder whose <rest> passes rest_ok.

    The check stops e.g. mode metadata_plus_code from matching the
    metadata_plus_code_with_tags file, or code_metadata matching code_metadata_tags.
    """
    hits = []
    for path in sorted(glob.glob(os.path.join(folder, f"{prefix}*{suffix}"))):
        rest = os.path.basename(path)[len(prefix):-len(suffix)]
        if rest_ok(rest):
            hits.append(path)
    return hits[0] if hits else None


def retrieval_dir(dataset: str, retriever: str) -> str:
    return os.path.join(RUNS_DIR, "retrieval", dataset, retriever)


def retrieval_run(dataset: str, retriever: str, mode: str, kind: str = "ranked_results") -> Optional[str]:
    """kind: ranked_results | metrics. File: <dataset>_<mode>_<org>__<model>_<kind>.json"""
    # <rest> is the encoder name "<org>__<model>"; its <org> part has no "_".
    return _one(retrieval_dir(dataset, retriever), f"{dataset}_{mode}_", f"_{kind}.json",
                lambda rest: "__" in rest and "_" not in rest.split("__", 1)[0])


def reranking_dir(dataset: str, retriever: str, first_stage: str) -> str:
    return os.path.join(RUNS_DIR, "reranking", dataset, retriever, first_stage)


def reranking_run(dataset: str, retriever: str, first_stage: str, mode: str,
                  kind: str = "reranked_results") -> Optional[str]:
    """mode: code_only | code_metadata | code_metadata_tags; kind: reranked_results | metrics"""
    # <rest> starts with the LLM backend (e.g. "ida_pointwise_..."), never with "tags_".
    return _one(reranking_dir(dataset, retriever, first_stage), f"{dataset}_{mode}_", f"_{kind}.json",
                lambda rest: not rest.startswith("tags_"))
