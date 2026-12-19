"""
LLM pointwise reranker for COIR-style retrieval experiments using IDA/local/HF backends.

Incremental prompt modes:
  1. code_only            -> Query + Document/Code
  2. code_metadata        -> Query + Document/Code + Metadata
  3. code_metadata_tags   -> Query + Document/Code + selected Metadata + selected Tags

This version uses a simple yes/no relevance prompt and only includes concise,
reranker-relevant metadata fields in the prompt. Metadata/tag field selection
lives in metadata_fields.py; prompt construction and token-budget truncation
live in prompt_builder.py.

Backend note:
  Hugging Face hosted inference does not consistently expose next-token Yes/No
  logprobs across all models/providers. Therefore this script uses deterministic
  generation and maps generated answers to scores:
      yes -> 1.0
      no  -> 0.0
      unclear -> 0.5
  Python's stable sorting preserves the first-stage order for ties.
"""

import argparse
import json
import os
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

try:
    import yaml
except ImportError:
    yaml = None

from tqdm import tqdm

from coir.data_loader import get_tasks
from coir.beir.retrieval.evaluation import EvaluateRetrieval

from src.retrievers.text_builder import build_document_text
from src.utils.io_utils import ensure_dir, load_metadata_jsonl, save_json
from src.llms.llm_client import PointwiseLLMClient
from src.utils.cost_tracking import CostTracker
from src.rerankers.metadata_fields import (
    build_metadata_id_index,
    get_metadata_for_doc_id,
    metadata_to_text,
    tags_to_text,
    unwrap_metadata_object,
)
from src.rerankers.prompt_builder import (
    build_yes_no_prompt_with_document_budget,
    remove_dataset_task_lines,
)


VALID_MODES = ["code_only", "code_metadata", "code_metadata_tags"]


def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_coir_dataset(dataset: str):
    tasks = get_tasks(tasks=[dataset])
    if dataset not in tasks:
        raise ValueError(
            f"Dataset '{dataset}' could not be loaded. Loaded keys: {list(tasks.keys())}"
        )
    return tasks[dataset]


def safe_name(name: str) -> str:
    return name.replace("/", "__").replace(" ", "_").replace(":", "_")


def keep_top_k(results: Dict[str, Dict[str, float]], top_k: int) -> Dict[str, Dict[str, float]]:
    trimmed: Dict[str, Dict[str, float]] = {}
    for qid, doc_scores in results.items():
        ranked = sorted(doc_scores.items(), key=lambda item: item[1], reverse=True)
        trimmed[qid] = dict(ranked[:top_k])
    return trimmed


def restrict_queries_for_debug(
    first_stage_results: Dict[str, Dict[str, float]],
    queries: Dict[str, str],
    qrels: Dict[str, Dict[str, int]],
    max_queries: int,
):
    keep_qids = list(first_stage_results.keys())[:max_queries]

    first_stage_results = {
        qid: first_stage_results[qid]
        for qid in keep_qids
        if qid in first_stage_results
    }
    queries = {qid: queries[qid] for qid in keep_qids if qid in queries}
    qrels = {qid: qrels[qid] for qid in keep_qids if qid in qrels}

    return first_stage_results, queries, qrels


def build_code_candidate_texts(corpus: Dict[str, Dict[str, Any]]) -> Dict[str, str]:
    """
    Build code-only candidate texts for the DOCUMENT section.

    For all incremental modes, DOCUMENT contains code/document text.
    Metadata/tags are added separately by the prompt builder.
    """
    candidate_texts: Dict[str, str] = {}

    for doc_id, doc in tqdm(corpus.items(), desc="building candidate texts [code_only]", total=len(corpus)):
        corpus_text = doc.get("text", "")

        try:
            candidate_text = build_document_text(
                meta_obj={},
                corpus_text=corpus_text,
                retrieval_mode="code_only",
            )
        except Exception:
            candidate_text = corpus_text

        candidate_text = remove_dataset_task_lines(candidate_text)
        if not candidate_text.strip():
            candidate_text = "empty code artifact"

        candidate_texts[doc_id] = candidate_text

    return candidate_texts


def load_prompt_field_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        if path.endswith((".yaml", ".yml")):
            if yaml is not None:
                return yaml.safe_load(f)
            return json.load(f)
        return json.load(f)


def print_prompt_for_debug(qid: str, doc_id: str, prompt: str, printed_count: int) -> None:
    print("\n" + "=" * 100, flush=True)
    print(f"[PROMPT DEBUG #{printed_count}] qid={qid} doc_id={doc_id}", flush=True)
    print("-" * 100, flush=True)
    print(prompt, flush=True)
    print("=" * 100 + "\n", flush=True)


def rerank_with_llm_pointwise(
    reranker: PointwiseLLMClient,
    queries: Dict[str, str],
    first_stage_results: Dict[str, Dict[str, float]],
    candidate_texts: Dict[str, str],
    metadata_map: Dict[str, Dict[str, Any]],
    dataset_prompt_config: Dict[str, Any],
    mode: str,
    top_k_out: int,
    batch_size: int,
    print_prompts: bool,
    max_print_prompts: int,
) -> Tuple[Dict[str, Dict[str, float]], int]:
    reranked_results: Dict[str, Dict[str, float]] = {}
    total_pairs = 0
    printed_prompts = 0

    # LLM batching across queries: prompts from consecutive queries share one
    # pool of batch_size concurrent calls. A new call starts as soon as any call
    # finishes (no waiting for the slowest call of a batch), so batch_size calls
    # stay in flight, e.g. 250 = up to 2.5 queries of top-100 at once. Each pair
    # is scored independently, so scores match per-query batching.
    # local_hf keeps true batched generation via score_yes_batch.
    query_doc_ids: Dict[str, List[str]] = {}
    pair_scores: Dict[Tuple[str, str], float] = {}
    streaming = reranker.backend != "local_hf"
    executor = ThreadPoolExecutor(max_workers=max(int(batch_size), 1)) if streaming else None
    in_flight: "deque[Tuple[str, str, Any]]" = deque()  # (qid, doc_id, future)
    pending_local: List[Tuple[str, str, str]] = []

    def drain(max_outstanding: int) -> None:
        nonlocal total_pairs
        while len(in_flight) > max_outstanding:
            d_qid, d_doc_id, future = in_flight.popleft()
            pair_scores[(d_qid, d_doc_id)] = future.result()
            total_pairs += 1

    def flush_local() -> None:
        nonlocal total_pairs
        if not pending_local:
            return
        batch_scores = reranker.score_yes_batch(prompts=[p for _, _, p in pending_local], batch_size=batch_size)
        for (p_qid, p_doc_id, _), score in zip(pending_local, batch_scores):
            pair_scores[(p_qid, p_doc_id)] = score
            total_pairs += 1
        pending_local.clear()

    for qid, doc_scores in tqdm(first_stage_results.items(), desc=f"LLM pointwise reranking [{mode}]"):
        if qid not in queries:
            continue

        query_text = queries[qid]
        doc_ids = list(doc_scores.keys())
        prompts = []

        for doc_id in doc_ids:
            candidate_text = candidate_texts.get(doc_id, "")
            if not candidate_text.strip():
                candidate_text = "empty code artifact"

            meta_obj = get_metadata_for_doc_id(metadata_map, doc_id)

            if mode in {"code_metadata", "code_metadata_tags"}:
                metadata_text = metadata_to_text(meta_obj=meta_obj, dataset_prompt_config=dataset_prompt_config)
            else:
                metadata_text = ""

            if mode == "code_metadata_tags":
                tags_text = tags_to_text(meta_obj=meta_obj, dataset_prompt_config=dataset_prompt_config)
            else:
                tags_text = ""

            try:
                prompt, prompt_info = build_yes_no_prompt_with_document_budget(
                    query=query_text,
                    candidate_text=candidate_text,
                    metadata_text=metadata_text,
                    tags_text=tags_text,
                    tokenizer=reranker.tokenizer,
                    max_input_tokens=reranker.max_input_tokens,
                    mode=mode,
                )
            except ValueError as exc:
                raise ValueError(f"Failed to build prompt for qid={qid}, doc_id={doc_id}: {exc}") from exc

            if print_prompts and (max_print_prompts < 0 or printed_prompts < max_print_prompts):
                if mode in {"code_metadata", "code_metadata_tags"} and not meta_obj:
                    print(f"[metadata debug] no metadata found for doc_id={doc_id}", flush=True)
                elif mode in {"code_metadata", "code_metadata_tags"} and not metadata_text and not tags_text:
                    print(
                        f"[metadata debug] metadata found for doc_id={doc_id}, "
                        f"but configured fields produced empty metadata/tags",
                        flush=True,
                    )
                    print(
                        f"[metadata debug] available metadata keys for doc_id={doc_id}: "
                        f"{list(unwrap_metadata_object(meta_obj).keys())}",
                        flush=True,
                    )

                if prompt_info.get("document_truncated"):
                    print(
                        f"[prompt debug] document/code truncated as final fallback for doc_id={doc_id}: "
                        f"doc_tokens {prompt_info['document_tokens_before_truncation']} -> "
                        f"{prompt_info['document_tokens_after_truncation']}; "
                        f"final_prompt_tokens={prompt_info['final_prompt_tokens']}/"
                        f"{reranker.max_input_tokens}",
                        flush=True,
                    )

                if prompt_info.get("query_style_metadata_removed"):
                    print(
                        f"[prompt debug] query-style metadata removed for doc_id={doc_id}; "
                        f"final_prompt_tokens={prompt_info['final_prompt_tokens']}/"
                        f"{reranker.max_input_tokens}",
                        flush=True,
                    )

                if prompt_info.get("tags_truncated"):
                    print(
                        f"[prompt debug] tags truncated for doc_id={doc_id}: "
                        f"tag_tokens {prompt_info['tags_tokens_before_truncation']} -> "
                        f"{prompt_info['tags_tokens_after_truncation']}; "
                        f"final_prompt_tokens={prompt_info['final_prompt_tokens']}/"
                        f"{reranker.max_input_tokens}",
                        flush=True,
                    )

                if prompt_info.get("metadata_truncated"):
                    print(
                        f"[prompt debug] metadata truncated for doc_id={doc_id}: "
                        f"metadata_tokens {prompt_info['metadata_tokens_before_truncation']} -> "
                        f"{prompt_info['metadata_tokens_after_truncation']}; "
                        f"final_prompt_tokens={prompt_info['final_prompt_tokens']}/"
                        f"{reranker.max_input_tokens}",
                        flush=True,
                    )

                printed_prompts += 1
                print_prompt_for_debug(qid=qid, doc_id=doc_id, prompt=prompt, printed_count=printed_prompts)

            prompts.append(prompt)

        query_doc_ids[qid] = doc_ids
        if streaming:
            for doc_id, prompt in zip(doc_ids, prompts):
                # Truncate here, on the main thread: the tokenizer is not thread-safe.
                truncated = reranker._truncate_prompt(prompt)
                in_flight.append((qid, doc_id, executor.submit(reranker.score_one, truncated, False)))
            # Keep the pool fed (queued work = 2x the pool) without holding
            # the whole run's prompts in memory.
            drain(2 * batch_size)
        else:
            pending_local.extend((qid, doc_id, prompt) for doc_id, prompt in zip(doc_ids, prompts))
            if len(pending_local) >= batch_size:
                flush_local()

    if streaming:
        drain(0)
        executor.shutdown()
    else:
        flush_local()

    for qid, doc_ids in query_doc_ids.items():
        scored_docs = [(doc_id, pair_scores[(qid, doc_id)]) for doc_id in doc_ids]
        # Stable sort: candidates with the same generated score keep the original first-stage order.
        scored_docs.sort(key=lambda item: item[1], reverse=True)
        reranked_results[qid] = {doc_id: float(score) for doc_id, score in scored_docs[:top_k_out]}

    return reranked_results, total_pairs


def run_one_mode(
    args: argparse.Namespace,
    mode: str,
    corpus: Dict[str, Dict[str, Any]],
    queries: Dict[str, str],
    qrels: Dict[str, Dict[str, int]],
    first_stage_results: Dict[str, Dict[str, float]],
    metadata_map: Dict[str, Dict[str, Any]],
    dataset_prompt_config: Dict[str, Any],
    candidate_texts: Dict[str, str],
    reranker: PointwiseLLMClient,
    common_times: Dict[str, float],
    cost_tracker: Optional[CostTracker] = None,
) -> Dict[str, Any]:
    mode_start = time.perf_counter()
    cost_start_idx = len(cost_tracker.calls) if cost_tracker is not None else 0

    t0 = time.perf_counter()
    reranked_results, total_pairs_scored = rerank_with_llm_pointwise(
        reranker=reranker,
        queries=queries,
        first_stage_results=first_stage_results,
        candidate_texts=candidate_texts,
        metadata_map=metadata_map,
        dataset_prompt_config=dataset_prompt_config,
        mode=mode,
        top_k_out=args.top_k_out,
        batch_size=args.batch_size,
        print_prompts=args.print_prompts,
        max_print_prompts=args.max_print_prompts,
    )
    rerank_seconds = time.perf_counter() - t0

    t0 = time.perf_counter()
    evaluator = EvaluateRetrieval()
    ndcg, map_, recall, precision = evaluator.evaluate(qrels, reranked_results, evaluator.k_values)
    metric_eval_seconds = time.perf_counter() - t0

    total_runtime_seconds = time.perf_counter() - mode_start
    n_queries = len(reranked_results)
    model_name = safe_name(args.llm_model)

    if args.run_name:
        run_name = f"{args.run_name}_{mode}"
    else:
        run_name = (
            f"{args.dataset}_{mode}_{args.llm_backend}_pointwise_"
            f"{model_name}_top{args.top_k_in}_tok{args.max_input_tokens}_b{args.batch_size}"
        )

    reranked_path = os.path.join(args.results_dir, f"{run_name}_reranked_results.json")
    metrics_path = os.path.join(args.results_dir, f"{run_name}_metrics.json")

    efficiency = {
        **common_times,
        "rerank_seconds": round(rerank_seconds, 4),
        "metric_eval_seconds": round(metric_eval_seconds, 4),
        "mode_runtime_seconds": round(total_runtime_seconds, 4),
        "n_queries": n_queries,
        "top_k_in": args.top_k_in,
        "top_k_out": args.top_k_out,
        "batch_size": args.batch_size,
        "total_pairs_scored": total_pairs_scored,
        "ms_per_query": round(1000 * rerank_seconds / max(n_queries, 1), 4),
        "ms_per_pair": round(1000 * rerank_seconds / max(total_pairs_scored, 1), 4),
        "pairs_per_second": round(total_pairs_scored / max(rerank_seconds, 1e-12), 4),
        "manual_truncation": True,
        "document_first_truncation": False,
        "document_truncation": "only_if_metadata_and_tags_are_not_enough",
        "auxiliary_first_truncation": True,
        "metadata_first_cleanup": "remove_query_style_metadata",
        "metadata_truncation_before_tags": True,
        "tags_truncation_before_document": True,
        "skip_oversized_candidates": False,
        "fallback_score_for_oversized": None,
        "tokenizer_truncation": True,
        "max_input_tokens": args.max_input_tokens,
        "truncation_side": "remove_query_style_metadata_then_metadata_then_tags_then_document",
        "backend": args.llm_backend,
        "hf_provider": args.hf_provider,
        "ida_base_url": args.ida_base_url,
        "scoring": "yes_no_logprob" if args.llm_backend == "ida" else "generated_yes_no_binary",
        "prompt_mode_aware": True,
        "prompt_uses_code": True,
        "prompt_uses_metadata": mode in {"code_metadata", "code_metadata_tags"},
        "prompt_uses_tags": mode == "code_metadata_tags",
        "metadata_tag_config": args.metadata_tag_config,
        "print_prompts": args.print_prompts,
        "max_print_prompts": args.max_print_prompts,
    }

    cost_summary = (
        cost_tracker.summary_slice(cost_start_idx, name=mode)
        if cost_tracker is not None
        else None
    )

    metrics = {
        "dataset": args.dataset,
        "mode": mode,
        "reranker": f"{args.llm_backend}_pointwise_yes_no_incremental_prompt",
        "llm_model": args.llm_model,
        "tokenizer_name": args.tokenizer_name,
        "task_type": args.task_type,
        "first_stage_results": args.first_stage_results,
        "metadata_tag_config": args.metadata_tag_config,
        "NDCG": ndcg,
        "MAP": map_,
        "Recall": recall,
        "Precision": precision,
        "efficiency": efficiency,
        "cost": cost_summary,
    }

    save_json(reranked_results, reranked_path)
    save_json(metrics, metrics_path)

    print(f"\n=== LLM POINTWISE RERANKED EFFECTIVENESS [{mode}] ===", flush=True)
    print("NDCG:", ndcg, flush=True)
    print("MAP:", map_, flush=True)
    print("Recall:", recall, flush=True)
    print("Precision:", precision, flush=True)
    print(f"\n[save] reranked results: {reranked_path}", flush=True)
    print(f"[save] metrics: {metrics_path}", flush=True)

    return metrics


def main() -> None:
    overall_start = time.perf_counter()

    parser = argparse.ArgumentParser(
        description=(
            "Rerank top-k first-stage COIR retrieval results using a modular LLM backend "
            "(ida, local_hf/hf_local, hf_text, or hf_chat) with incremental prompt modes."
        )
    )

    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--metadata_path", type=str, required=True)
    parser.add_argument("--first_stage_results", type=str, required=True)

    parser.add_argument(
        "--metadata_tag_config",
        type=str,
        default="src/retrievers/configs/retrieval_fields.yaml",
        help="YAML/JSON config specifying metadata/tag fields to include in the LLM prompt.",
    )

    parser.add_argument(
        "--mode",
        type=str,
        nargs="+",
        required=True,
        choices=VALID_MODES,
        help="One or more modes: code_only code_metadata code_metadata_tags",
    )

    parser.add_argument(
        "--llm_backend",
        type=str,
        default="ida",
        choices=["ida", "local_hf", "hf_local", "hf_text", "hf_chat"],
        help=(
            "LLM backend: ida=IDA API; local_hf/hf_local=local transformers model.generate; "
            "hf_text/hf_chat=HF hosted Inference Providers."
        ),
    )
    parser.add_argument(
        "--llm_model",
        type=str,
        default="qwen-2.5-coder-7b-instruct",
        help="Model name for the selected backend.",
    )
    parser.add_argument(
        "--tokenizer_name",
        type=str,
        default=None,
        help=(
            "Tokenizer name. Defaults to --llm_model. For IDA qwen-2.5-coder-7b-instruct, "
            "use Qwen/Qwen2.5-Coder-7B-Instruct if needed."
        ),
    )
    parser.add_argument("--request_timeout", type=float, default=120.0)
    parser.add_argument("--max_new_tokens", type=int, default=3)
    parser.add_argument("--top_logprobs", type=int, default=20)

    # IDA backend options
    parser.add_argument("--ida_base_url", type=str, default="http://api.llm.apps.os.dcs.gla.ac.uk/v1")
    parser.add_argument("--ida_api_key_env", type=str, default="IDA_LLM_API_KEY")

    # Hugging Face backend options
    parser.add_argument("--hf_token_env", type=str, default="HF_TOKEN")
    parser.add_argument(
        "--hf_provider",
        type=str,
        default="auto",
        help="HF inference provider, e.g. featherless-ai. Use only with hf_text/hf_chat.",
    )

    parser.add_argument("--task_type", type=str, default="text_to_code")
    parser.add_argument("--top_k_in", type=int, default=100)
    parser.add_argument("--top_k_out", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--max_queries", type=int, default=-1)
    parser.add_argument("--results_dir", type=str, default="results/reranking/llm_pointwise")
    parser.add_argument("--run_name", type=str, default=None)
    parser.add_argument("--max_input_tokens", type=int, default=8192)
    parser.add_argument("--print_prompts", action="store_true")
    parser.add_argument("--max_print_prompts", type=int, default=5)

    args = parser.parse_args()

    if args.tokenizer_name is None:
        args.tokenizer_name = args.llm_model

    ensure_dir(args.results_dir)

    if not os.path.exists(args.metadata_path):
        raise FileNotFoundError(f"Metadata file not found: {args.metadata_path}")
    if not os.path.exists(args.first_stage_results):
        raise FileNotFoundError(f"First-stage result file not found: {args.first_stage_results}")
    if any(mode in {"code_metadata", "code_metadata_tags"} for mode in args.mode):
        if not os.path.exists(args.metadata_tag_config):
            raise FileNotFoundError(f"Metadata/tag config file not found: {args.metadata_tag_config}")

    t0 = time.perf_counter()
    corpus, queries, qrels = load_coir_dataset(args.dataset)
    task_load_seconds = time.perf_counter() - t0

    print(f"[llm_pointwise] dataset={args.dataset}", flush=True)
    print(f"[llm_pointwise] corpus={len(corpus)} queries={len(queries)} qrels={len(qrels)}", flush=True)
    print(f"[llm_pointwise] modes={args.mode}", flush=True)
    print(f"[llm_pointwise] first_stage_results={args.first_stage_results}", flush=True)
    print(f"[llm_pointwise] metadata_tag_config={args.metadata_tag_config}", flush=True)
    print(f"[llm_pointwise] llm_model={args.llm_model}", flush=True)
    print(f"[llm_pointwise] tokenizer_name={args.tokenizer_name}", flush=True)
    print(f"[llm_pointwise] llm_backend={args.llm_backend}", flush=True)
    print(f"[llm_pointwise] hf_provider={args.hf_provider}", flush=True)
    print(f"[llm_pointwise] ida_base_url={args.ida_base_url}", flush=True)
    print(f"[llm_pointwise] top_k_in={args.top_k_in} top_k_out={args.top_k_out}", flush=True)
    print(f"[llm_pointwise] batch_size={args.batch_size}", flush=True)
    print(f"[llm_pointwise] max_input_tokens={args.max_input_tokens}", flush=True)
    print(f"[llm_pointwise] max_new_tokens={args.max_new_tokens}", flush=True)
    print(f"[llm_pointwise] top_logprobs={args.top_logprobs}", flush=True)

    t0 = time.perf_counter()
    first_stage_results = load_json(args.first_stage_results)
    first_stage_results = keep_top_k(first_stage_results, args.top_k_in)
    first_stage_load_seconds = time.perf_counter() - t0

    if args.max_queries is not None and args.max_queries > 0:
        print(f"[llm_pointwise] max_queries active: {args.max_queries}", flush=True)
        first_stage_results, queries, qrels = restrict_queries_for_debug(
            first_stage_results=first_stage_results,
            queries=queries,
            qrels=qrels,
            max_queries=args.max_queries,
        )

    t0 = time.perf_counter()
    metadata_map = load_metadata_jsonl(args.metadata_path)
    metadata_map = build_metadata_id_index(metadata_map)
    metadata_load_seconds = time.perf_counter() - t0
    print(f"[llm_pointwise] metadata_index_size={len(metadata_map)}", flush=True)

    if any(mode in {"code_metadata", "code_metadata_tags"} for mode in args.mode):
        metadata_tag_config = load_prompt_field_config(args.metadata_tag_config)
        if args.dataset not in metadata_tag_config:
            raise ValueError(
                f"Dataset '{args.dataset}' not found in metadata/tag config. "
                f"Available datasets: {list(metadata_tag_config.keys())}"
            )
        dataset_prompt_config = metadata_tag_config[args.dataset]
    else:
        dataset_prompt_config = {}

    t0 = time.perf_counter()
    candidate_texts = build_code_candidate_texts(corpus=corpus)
    candidate_text_build_seconds = time.perf_counter() - t0

    cost_tracker = CostTracker(name=f"rerank_pointwise:{args.dataset}")

    t0 = time.perf_counter()
    reranker = PointwiseLLMClient(
        backend=args.llm_backend,
        model_name=args.llm_model,
        tokenizer_name=args.tokenizer_name,
        max_input_tokens=args.max_input_tokens,
        max_new_tokens=args.max_new_tokens,
        request_timeout=args.request_timeout,
        ida_base_url=args.ida_base_url,
        ida_api_key_env=args.ida_api_key_env,
        top_logprobs=args.top_logprobs,
        hf_token_env=args.hf_token_env,
        hf_provider=args.hf_provider,
        cost_tracker=cost_tracker,
    )
    model_load_seconds = time.perf_counter() - t0

    common_times = {
        "task_load_seconds": round(task_load_seconds, 4),
        "first_stage_load_seconds": round(first_stage_load_seconds, 4),
        "metadata_load_seconds": round(metadata_load_seconds, 4),
        "candidate_text_build_seconds": round(candidate_text_build_seconds, 4),
        "model_load_seconds": round(model_load_seconds, 4),
    }

    all_metrics: Dict[str, Any] = {}
    for mode in args.mode:
        all_metrics[mode] = run_one_mode(
            args=args,
            mode=mode,
            corpus=corpus,
            queries=queries,
            qrels=qrels,
            first_stage_results=first_stage_results,
            metadata_map=metadata_map,
            dataset_prompt_config=dataset_prompt_config,
            candidate_texts=candidate_texts,
            reranker=reranker,
            common_times=common_times,
            cost_tracker=cost_tracker,
        )

    total_runtime_seconds = time.perf_counter() - overall_start
    summary_path = os.path.join(
        args.results_dir,
        f"{args.dataset}_llm_pointwise_incremental_modes_summary_{safe_name(args.llm_model)}_top{args.top_k_in}.json",
    )
    save_json(
        {
            "dataset": args.dataset,
            "modes": args.mode,
            "llm_model": args.llm_model,
            "tokenizer_name": args.tokenizer_name,
            "first_stage_results": args.first_stage_results,
            "total_runtime_seconds": round(total_runtime_seconds, 4),
            "metrics_by_mode": all_metrics,
        },
        summary_path,
    )

    cost_path = os.path.join(
        args.results_dir,
        f"{args.dataset}_llm_pointwise_incremental_modes_cost_{safe_name(args.llm_model)}_top{args.top_k_in}.json",
    )
    cost_tracker.save(cost_path)

    print("\n=== ALL MODES FINISHED ===", flush=True)
    print(f"[save] summary: {summary_path}", flush=True)
    print(f"[save] cost/usage: {cost_path}", flush=True)


if __name__ == "__main__":
    main()
