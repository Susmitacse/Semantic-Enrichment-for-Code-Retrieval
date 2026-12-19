import os
import json
from typing import Any, Dict, List, Optional

from coir.data_loader import get_tasks
from coir.beir.retrieval.evaluation import EvaluateRetrieval

from src.config import ExperimentConfig
from src.utils.io_utils import save_json
from src.utils.metrics_utils import summarize_efficiency
from src.utils.cost_tracking import get_index_size_info
from src.utils.timing import elapsed, now

from src.retrievers.bm25_retriever import TimedBM25Retriever
from src.retrievers.dense_retriever import TimedDenseRetriever
from src.retrievers.rrf_retriever import TimedRRFHybridRetriever
from src.retrievers.rrf_dense_sparse_retriever import (
    TimedDenseSparseRRFRetriever,
)
from src.baselines.hyde_retriever import TimedHyDERetriever


def _normalize_query_id(qid: str) -> str:
    qid = str(qid)
    if qid.startswith("q"):
        return qid
    return "q" + qid


def _normalize_doc_id(doc_id: str) -> str:
    doc_id = str(doc_id)
    if doc_id.startswith("d"):
        return doc_id
    return "d" + doc_id


def _query_id_from_doc_id(doc_id: str) -> str:
    doc_id = str(doc_id)
    if doc_id.startswith("d"):
        return "q" + doc_id[1:]
    return "q" + doc_id


def _get_query_id_from_obj(obj: Dict[str, Any]) -> str:
    for key in ["_id", "id", "query_id", "qid", "query-id"]:
        if key in obj and obj[key] is not None:
            return _normalize_query_id(str(obj[key]))
    return ""


def _get_query_text_from_obj(obj: Dict[str, Any]) -> str:
    for key in ["text", "query", "question", "content"]:
        if key in obj and obj[key] is not None:
            return str(obj[key])
    return ""


def _get_obj_value(obj: Dict[str, Any], keys: List[str]) -> str:
    for key in keys:
        if key in obj and obj[key] is not None:
            return str(obj[key])
    return ""


def _get_relevance_from_obj(obj: Dict[str, Any]) -> int:
    for key in ["score", "relevance", "label", "rel"]:
        if key in obj and obj[key] is not None:
            try:
                return int(obj[key])
            except Exception:
                try:
                    return int(float(obj[key]))
                except Exception:
                    return 1
    return 1


def load_queries_from_hf_for_split(dataset_name: str, split: str) -> Dict[str, str]:
    """
    Load COIR queries for the requested train/test partition.

    For apps, HuggingFace structure is:
        dataset split names: corpus, queries
        query partition column: train/test

    So we load ds_obj["queries"] and filter by obj["partition"].
    """
    try:
        from datasets import load_dataset
    except Exception as e:
        raise RuntimeError(
            f"datasets.load_dataset is required for loading split={split}: {repr(e)}"
        )

    normalized_dataset = dataset_name.replace("_", "-")

    possible_repo_names = [
        f"CoIR-Retrieval/{dataset_name}-queries-corpus",
        f"CoIR-Retrieval/{normalized_dataset}-queries-corpus",
        f"CoIR-Retrieval/{dataset_name.replace('-', '')}-queries-corpus",
    ]

    possible_configs: List[Optional[str]] = [
        "default",
        None,
    ]

    last_error = None

    for repo_name in possible_repo_names:
        for config_name in possible_configs:
            try:
                if config_name is None:
                    ds_obj = load_dataset(repo_name)
                else:
                    ds_obj = load_dataset(repo_name, config_name)

                print(
                    f"[split-debug] loaded {repo_name}, config={config_name}, "
                    f"available_splits={list(ds_obj.keys())}",
                    flush=True,
                )

                if "queries" not in ds_obj:
                    continue

                queries: Dict[str, str] = {}

                for obj in ds_obj["queries"]:
                    partition = str(obj.get("partition", "")).lower()

                    if partition != split:
                        continue

                    qid = _get_query_id_from_obj(obj)
                    qtext = _get_query_text_from_obj(obj)

                    if qid and qtext:
                        queries[qid] = qtext

                if queries:
                    print(
                        f"[split] loaded {len(queries)} queries from {repo_name}, "
                        f"config={config_name}, partition={split}",
                        flush=True,
                    )
                    return queries

            except Exception as e:
                last_error = e
                continue

    raise RuntimeError(
        f"Could not load queries for dataset={dataset_name}, partition={split}. "
        f"Last error: {repr(last_error)}"
    )
    
def load_qrels_from_hf_for_split(
    dataset_name: str,
    split: str,
    queries: Dict[str, str],
) -> Dict[str, Dict[str, int]]:
    """
    Build train/test qrels for COIR apps-style datasets.

    For apps, each query qN corresponds to document dN.
    Example:
        q1 -> d1
        q18762 -> d18762

    This is used for train retrieval and hard-negative mining.
    """
    qrels: Dict[str, Dict[str, int]] = {}

    for qid in queries.keys():
        qid = _normalize_query_id(qid)

        if qid.startswith("q"):
            doc_id = "d" + qid[1:]
        else:
            doc_id = "d" + qid

        qrels[qid] = {
            doc_id: 1
        }

    print(
        f"[split] built aligned qrels for {len(qrels)} queries, partition={split}",
        flush=True,
    )

    return qrels

    

def load_coir_data_for_split(config: ExperimentConfig):
    """
    Load COIR data for either test or train.

    Default behavior:
      split=test -> use the default COIR evaluation split from get_tasks().

    Training behavior:
      split=train -> keep the corpus from get_tasks(), but load train queries
      and train qrels from HuggingFace.
    """
    tasks = get_tasks(tasks=[config.dataset])

    if config.dataset not in tasks:
        raise ValueError(
            f"Dataset '{config.dataset}' was not loaded. "
            f"Available keys: {list(tasks.keys())}"
        )

    corpus, eval_queries, eval_qrels = tasks[config.dataset]

    split = getattr(config, "split", "test")
    split = str(split).lower()

    if split == "test":
        print("[split] using default COIR test/evaluation split")
        return corpus, eval_queries, eval_qrels, split

    if split == "train":
        print("[split] loading train queries/qrels for cross-encoder training retrieval")
        train_queries = load_queries_from_hf_for_split(config.dataset, "train")
        train_qrels = load_qrels_from_hf_for_split(
            dataset_name=config.dataset,
            split="train",
            queries=train_queries,
        )
        return corpus, train_queries, train_qrels, split

    raise ValueError(f"Unknown split={split}. Use --split train or --split test.")


def load_all_queries_for_debug(
    dataset_name: str,
    eval_queries: Dict[str, str],
) -> Dict[str, str]:
    """
    Load extra train/all queries for debug lookup only.

    COIR's evaluation split may contain only test queries. But in COSQA,
    retrieved documents may correspond to train queries, e.g. d18762 -> q18762.
    This function tries to load the full query set from the HuggingFace dataset
    and merges it with the evaluation queries.

    If loading fails, it safely falls back to eval_queries.
    """
    all_queries: Dict[str, str] = {
        _normalize_query_id(qid): qtext
        for qid, qtext in eval_queries.items()
    }

    try:
        from datasets import load_dataset
    except Exception as e:
        print(f"[debug] datasets.load_dataset unavailable: {repr(e)}")
        print("[debug] using only evaluation queries for doc_id -> query lookup")
        return all_queries

    normalized_dataset = dataset_name.replace("_", "-")

    possible_repo_names = [
        f"CoIR-Retrieval/{dataset_name}-queries-corpus",
        f"CoIR-Retrieval/{normalized_dataset}-queries-corpus",
        f"CoIR-Retrieval/{dataset_name.replace('-', '')}-queries-corpus",
    ]

    possible_configs: List[Optional[str]] = [
        "queries",
        "query",
        None,
    ]

    for repo_name in possible_repo_names:
        for config_name in possible_configs:
            try:
                if config_name is None:
                    ds_obj = load_dataset(repo_name)
                else:
                    ds_obj = load_dataset(repo_name, config_name)

                added = 0

                for split_name, split_data in ds_obj.items():
                    for obj in split_data:
                        qid = _get_query_id_from_obj(obj)
                        qtext = _get_query_text_from_obj(obj)

                        if qid and qtext:
                            if qid not in all_queries:
                                added += 1
                            all_queries[qid] = qtext

                print(
                    f"[debug] loaded query lookup from {repo_name}, "
                    f"config={config_name}, total_queries={len(all_queries)}, added={added}"
                )

                return all_queries

            except Exception:
                continue

    print(
        "[debug] could not load full train/test query lookup from HF; "
        "using only evaluation queries"
    )
    print(f"[debug] total debug queries available: {len(all_queries)}")

    return all_queries


def build_doc_to_query_from_qrels(
    queries_for_debug: Dict[str, str],
    qrels: Dict[str, Dict[str, int]],
) -> Dict[str, Dict[str, str]]:
    """
    Build reverse lookup from qrels.

    qrels gives:
        query_id -> relevant doc_id

    For debugging we need:
        doc_id -> query_id/query text

    This is used first. If a doc is not in qrels, we fallback to id alignment:
        d18762 -> q18762
    """
    doc_to_query: Dict[str, Dict[str, str]] = {}

    for qid, rel_docs in qrels.items():
        qid = _normalize_query_id(qid)
        query_text = queries_for_debug.get(qid, "")

        for doc_id in rel_docs.keys():
            doc_id = _normalize_doc_id(doc_id)

            if doc_id not in doc_to_query:
                doc_to_query[doc_id] = {
                    "doc_query_id": qid,
                    "doc_query": query_text,
                    "match_source": "qrels",
                }

    return doc_to_query


def save_grouped_retrieved_doc_queries(
    eval_queries: Dict[str, str],
    queries_for_debug: Dict[str, str],
    qrels: Dict[str, Dict[str, int]],
    ranked_results: Dict[str, Dict[str, float]],
    output_path: str,
    top_k: int = 20,
) -> None:
    """
    Save a grouped JSONL debug file.

    Each line represents one current query and its top-k retrieved documents.

    For each retrieved document, this saves:
        doc_id
        score
        doc_query_id
        doc_query

    doc_query is found by:
        1. qrels reverse lookup, if available
        2. COSQA-style ID fallback, e.g. d18762 -> q18762
    """
    parent = os.path.dirname(output_path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    doc_to_query = build_doc_to_query_from_qrels(
        queries_for_debug=queries_for_debug,
        qrels=qrels,
    )

    with open(output_path, "w", encoding="utf-8") as f:
        for query_id, doc_scores in ranked_results.items():
            query_id = _normalize_query_id(query_id)
            query_text = eval_queries.get(query_id, queries_for_debug.get(query_id, ""))

            sorted_docs = sorted(
                doc_scores.items(),
                key=lambda item: item[1],
                reverse=True,
            )[:top_k]

            retrieved = []

            for doc_id, score in sorted_docs:
                doc_id = _normalize_doc_id(doc_id)

                matched = doc_to_query.get(doc_id)

                if matched is None:
                    possible_qid = _query_id_from_doc_id(doc_id)

                    if possible_qid in queries_for_debug:
                        matched = {
                            "doc_query_id": possible_qid,
                            "doc_query": queries_for_debug[possible_qid],
                            "match_source": "id_fallback",
                        }

                if matched is None:
                    matched = {
                        "doc_query_id": "",
                        "doc_query": "",
                        "match_source": "not_found",
                    }

                retrieved.append(
                    {
                        "doc_id": doc_id,
                        "score": float(score),
                        "doc_query_id": matched["doc_query_id"],
                        "doc_query": matched["doc_query"],
                    }
                )

            row = {
                "query_id": query_id,
                "query": query_text,
                "retrieved": retrieved,
            }

            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def run_single_mode(
    retrieval_mode: str,
    config: ExperimentConfig,
    corpus: Dict[str, Dict[str, str]],
    queries: Dict[str, str],
    queries_for_debug: Dict[str, str],
    qrels: Dict[str, Dict[str, int]],
    task_load_seconds: float,
) -> Dict[str, Any]:
    print("\n" + "=" * 80)
    print(f"[run] retrieval mode: {retrieval_mode}")
    print("=" * 80)

    mode_start = now()

    retrieval_fields_path = "src/retrievers/configs/retrieval_fields.yaml"

    if config.retriever == "dense":
        searcher = TimedDenseRetriever(
            dataset=config.dataset,
            metadata_path=config.metadata_path,
            embed_model=config.embed_model,
            cache_dir=config.cache_dir,
            batch_size=config.batch_size,
            use_faiss=config.use_faiss,
            measure_query_times=config.measure_query_times,
            retrieval_mode=retrieval_mode,
            retrieval_fields_path=retrieval_fields_path,
            debug_fields=False,
        )

    elif config.retriever in ["sparse", "bm25"]:
        searcher = TimedBM25Retriever(
            dataset=config.dataset,
            metadata_path=config.metadata_path,
            retrieval_mode=retrieval_mode,
            measure_query_times=config.measure_query_times,
            retrieval_fields_path=retrieval_fields_path,
            debug_fields=False,
        )

    elif config.retriever == "rrf":
        searcher = TimedRRFHybridRetriever(
            dataset=config.dataset,
            metadata_path=config.metadata_path,
            embed_model=config.embed_model,
            cache_dir=config.cache_dir,
            batch_size=config.batch_size,
            use_faiss=config.use_faiss,
            measure_query_times=config.measure_query_times,
            retrieval_mode=retrieval_mode,
            backend=config.backend,
            retrieval_fields_path=retrieval_fields_path,
            debug_fields=False,
        )

    elif config.retriever == "rrf_dense_sparse":
        dense_searcher = TimedDenseRetriever(
            dataset=config.dataset,
            metadata_path=config.metadata_path,
            embed_model=config.embed_model,
            cache_dir=config.cache_dir,
            batch_size=config.batch_size,
            use_faiss=config.use_faiss,
            measure_query_times=config.measure_query_times,
            retrieval_mode=retrieval_mode,
            retrieval_fields_path=retrieval_fields_path,
            debug_fields=False,
        )

        sparse_searcher = TimedBM25Retriever(
            dataset=config.dataset,
            metadata_path=config.metadata_path,
            retrieval_mode=retrieval_mode,
            measure_query_times=config.measure_query_times,
            retrieval_fields_path=retrieval_fields_path,
            debug_fields=False,
        )

        searcher = TimedDenseSparseRRFRetriever(
            dense_retriever=dense_searcher,
            sparse_retriever=sparse_searcher,
            retrieval_mode=retrieval_mode,
            rrf_k=60,
            dense_weight=1.0,
            sparse_weight=1.0,
            rrf_candidate_k=1000,
            debug=False,
        )

    elif config.retriever == "hyde":
        searcher = TimedHyDERetriever(
            dataset=config.dataset,
            metadata_path=config.metadata_path,
            embed_model=config.embed_model,
            cache_dir=config.cache_dir,
            batch_size=config.batch_size,
            use_faiss=config.use_faiss,
            measure_query_times=config.measure_query_times,
            hyde_cache_dir=config.hyde_cache_dir,
            retrieval_fields_path=retrieval_fields_path,
            debug_fields=False,
            backend="bm25" if config.backend == "bm25" else "dense",
        )

    elif config.retriever == "hyde_rrf_dense_sparse":
        dense_hyde_searcher = TimedHyDERetriever(
            dataset=config.dataset,
            metadata_path=config.metadata_path,
            embed_model=config.embed_model,
            cache_dir=config.cache_dir,
            batch_size=config.batch_size,
            use_faiss=config.use_faiss,
            measure_query_times=config.measure_query_times,
            hyde_cache_dir=config.hyde_cache_dir,
            retrieval_fields_path=retrieval_fields_path,
            debug_fields=False,
            backend="dense",
        )

        sparse_hyde_searcher = TimedHyDERetriever(
            dataset=config.dataset,
            metadata_path=config.metadata_path,
            embed_model=config.embed_model,
            cache_dir=config.cache_dir,
            batch_size=config.batch_size,
            use_faiss=config.use_faiss,
            measure_query_times=config.measure_query_times,
            hyde_cache_dir=config.hyde_cache_dir,
            retrieval_fields_path=retrieval_fields_path,
            debug_fields=False,
            backend="bm25",
        )

        searcher = TimedDenseSparseRRFRetriever(
            dense_retriever=dense_hyde_searcher,
            sparse_retriever=sparse_hyde_searcher,
            retrieval_mode=retrieval_mode,
            rrf_k=60,
            dense_weight=1.0,
            sparse_weight=1.0,
            rrf_candidate_k=1000,
            debug=False,
        )

    else:
        raise ValueError(f"Unknown retriever: {config.retriever}")

    retriever = EvaluateRetrieval(searcher)
    retriever.k_values = [1, 3, 5, 10, 100, 1000]

    print(f"[run] retrieving with mode={retrieval_mode}...")
    t0 = now()
    results = retriever.retrieve(corpus, queries)
    retrieval_seconds = elapsed(t0)

    print(f"[run] evaluating mode={retrieval_mode}...")
    t0 = now()
    ndcg, map_, recall, precision = retriever.evaluate(
        qrels,
        results,
        retriever.k_values,
    )
    metric_eval_seconds = elapsed(t0)

    efficiency = summarize_efficiency(searcher.timing, len(queries))
    index_size = get_index_size_info(searcher)
    data_split = getattr(config, "split", "test")

    metrics: Dict[str, Any] = {
        "dataset": config.dataset,
        "split": data_split,
        "retrieval_mode": retrieval_mode,
        "retriever": config.retriever,
        "embed_model": "none" if config.retriever == "bm25" else config.embed_model,
        "metadata_path": config.metadata_path,
        "NDCG": ndcg,
        "MAP": map_,
        "Recall": recall,
        "Precision": precision,
        "efficiency": efficiency,
        "index_size": index_size,
        "timing": {
            "task_load_seconds": round(task_load_seconds, 4),
            "retrieval_seconds": round(retrieval_seconds, 4),
            "metric_eval_seconds": round(metric_eval_seconds, 4),
            "mode_total_seconds": round(elapsed(mode_start), 4),
        },
    }

    safe_model = config.embed_model.replace("/", "__")

    metrics_path = os.path.join(
        config.results_dir,
        f"{config.dataset}_{retrieval_mode}_{safe_model}_metrics.json",
    )

    ranked_path = os.path.join(
        config.results_dir,
        f"{config.dataset}_{retrieval_mode}_{safe_model}_ranked_results.json",
    )

    debug_path = os.path.join(
        config.results_dir,
        f"{config.dataset}_{retrieval_mode}_{safe_model}_grouped_query_debug_top20.jsonl",
    )

    save_json(metrics, metrics_path)
    save_json(results, ranked_path)

    save_grouped_retrieved_doc_queries(
        eval_queries=queries,
        queries_for_debug=queries_for_debug,
        qrels=qrels,
        ranked_results=results,
        output_path=debug_path,
        top_k=20,
    )

    print("\n[EFFECTIVENESS]")
    print("NDCG:", ndcg)
    print("MAP:", map_)
    print("Recall:", recall)
    print("Precision:", precision)

    print("\n[EFFICIENCY]")
    print(efficiency)

    print(f"\n[save] metrics: {metrics_path}")
    print(f"[save] ranked results: {ranked_path}")
    print(f"[save] grouped query debug: {debug_path}")

    return metrics


def run_experiment(config: ExperimentConfig) -> Dict[str, Any]:
    overall_start = now()

    print("[run] loading COIR dataset through coir-eval...")
    t0 = now()
    corpus, queries, qrels, data_split = load_coir_data_for_split(config)
    task_load_seconds = elapsed(t0)

    queries_for_debug = load_all_queries_for_debug(
        dataset_name=config.dataset,
        eval_queries=queries,
    )

    print(f"[run] dataset={config.dataset}")
    print(f"[run] split={data_split}")
    print(f"[run] corpus={len(corpus)} queries={len(queries)} qrels={len(qrels)}")
    print(f"[run] debug_queries={len(queries_for_debug)}")
    print(f"[run] metadata_path={config.metadata_path}")
    print(f"[run] embed_model={config.embed_model}")
    print(f"[run] modes={config.modes}")
    print(f"[run] task_load_seconds={task_load_seconds:.2f}")

    all_metrics: Dict[str, Any] = {}

    for mode in config.modes:
        all_metrics[mode] = run_single_mode(
            retrieval_mode=mode,
            config=config,
            corpus=corpus,
            queries=queries,
            queries_for_debug=queries_for_debug,
            qrels=qrels,
            task_load_seconds=task_load_seconds,
        )

    safe_model = config.embed_model.replace("/", "__")
    comparison_path = os.path.join(
        config.results_dir,
        f"{config.dataset}_{'_vs_'.join(config.modes)}_{safe_model}_comparison.json",
    )

    comparison = {
        "dataset": config.dataset,
        "split": data_split,
        "embed_model": config.embed_model,
        "metadata_path": config.metadata_path,
        "modes": config.modes,
        "total_runtime_seconds": round(elapsed(overall_start), 4),
        "results": all_metrics,
    }

    save_json(comparison, comparison_path)

    print("\n" + "=" * 80)
    print("[run] final comparison")
    print("=" * 80)

    for mode, metrics in all_metrics.items():
        print(f"\n[{mode}]")
        print("NDCG@10:", metrics["NDCG"].get("NDCG@10"))
        print("Recall@100:", metrics["Recall"].get("Recall@100"))
        print("Recall@1000:", metrics["Recall"].get("Recall@1000"))
        print("MAP@10:", metrics["MAP"].get("MAP@10"))
        print(
            "search_ms_per_query_avg:",
            metrics["efficiency"].get("search_ms_per_query_avg"),
        )

    print(f"\n[save] comparison: {comparison_path}")
