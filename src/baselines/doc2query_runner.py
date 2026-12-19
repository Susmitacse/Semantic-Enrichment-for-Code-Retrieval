"""
Doc2Query-style pseudo-query generation runner.

This is a separate pass from metadata generation. Metadata generation's
query_variants field is generated alongside many other fields in one crowded
JSON blob and ends up short/terse. This runner generates detailed,
user-search-like queries per corpus document, using their own dedicated
prompt (prompts/doc2query/<task_type>/<dataset>.txt), and saves them to:

    data/generated/doc2query/<dataset>_doc2query.jsonl

Output records use the same schema shape as enriched_metadata.jsonl so the
existing retrieval field-selection pipeline (text_builder.py) can consume
this file directly via --metadata_path, keyed on the "doc2query.queries"
field path:

    {"dataset":, "task_type":, "doc_id":, "code":, "metadata": {"doc2query": {"queries": [...]}}}

Supports the same resume/batch behavior as generate_metadata.py.
"""

import argparse
import json
import os
from typing import List, Optional

from tqdm import tqdm

from src.config import DEFAULT_GEN_MODEL
from src.generation.generator import generate_doc2query_batch, load_generator
from src.generation.metadata_runner import (
    get_document_text_for_generation,
    infer_task_type,
    load_coir_dataset,
)
from src.utils.cost_tracking import CostTracker
from src.utils.io_utils import ensure_dir


def build_output_path(output_dir: str, dataset: str) -> str:
    return os.path.join(output_dir, f"{dataset}_doc2query.jsonl")


def build_cost_path(output_dir: str, dataset: str) -> str:
    return os.path.join(output_dir, f"{dataset}_doc2query_cost.json")


def load_done_doc_ids(output_path: str) -> set:
    """
    doc_ids already present AND successfully generated (no generation_error)
    in an existing doc2query JSONL file.

    Error records are deliberately excluded so a rerun retries them instead of
    treating them as permanently done -- IDA occasionally 503s mid-run (model
    cold start / restart) and a naive "doc_id already in file" check would
    otherwise silently poison the resume logic, as happened on the first apps
    run (6718/8765 docs failed with a transient 503 and would never have been
    retried without this).
    """
    done_ids = set()

    if os.path.exists(output_path):
        with open(output_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue

                try:
                    obj = json.loads(line)
                except Exception:
                    continue

                doc_id = obj.get("doc_id")
                if not doc_id:
                    continue

                metadata_obj = obj.get("metadata", {})
                if isinstance(metadata_obj, dict) and "generation_error" in metadata_obj:
                    continue

                done_ids.add(doc_id)

    return done_ids


def generate_for_dataset(
    dataset: str,
    generator,
    output_dir: str,
    max_docs: int,
    max_input_chars: int,
    batch_size: int,
    max_new_tokens: int,
    task_type_override: Optional[str] = None,
    force_regenerate: bool = False,
) -> str:
    """
    Generate doc2query pseudo-queries for one dataset.

    Returns "finished" if generation ran, "skipped" if already complete.
    """
    output_path = build_output_path(output_dir, dataset)
    cost_path = build_cost_path(output_dir, dataset)

    task_type = task_type_override or infer_task_type(dataset)

    corpus, queries, qrels = load_coir_dataset(dataset)

    print("\n" + "=" * 80)
    print(f"[doc2query] dataset      : {dataset}")
    print(f"[doc2query] task_type    : {task_type}")
    print(f"[doc2query] corpus size  : {len(corpus)}")
    print(f"[doc2query] output path  : {output_path}")
    print("=" * 80)

    if force_regenerate and os.path.exists(output_path):
        print(f"[doc2query] force_regenerate=True, deleting old file: {output_path}")
        os.remove(output_path)

    done_ids = load_done_doc_ids(output_path)

    if len(done_ids) >= len(corpus):
        print(f"[doc2query] skipping {dataset}: doc2query generation already complete")
        print(f"[doc2query] processed docs: {len(done_ids)} / {len(corpus)}")
        return "skipped"

    if done_ids:
        print(f"[doc2query] resuming {dataset}: {len(done_ids)} docs already processed")
    else:
        print(f"[doc2query] starting {dataset} from scratch")

    items = list(corpus.items())

    if max_docs > 0:
        items = items[:max_docs]
        print(f"[doc2query] max_docs active: generating/checking first {max_docs} docs")

    items = [(doc_id, doc) for doc_id, doc in items if doc_id not in done_ids]

    cost_tracker = CostTracker(name=f"doc2query:{dataset}")

    with open(output_path, "a", encoding="utf-8") as out:
        batch: List = []

        for doc_id, doc in tqdm(items, total=len(items), desc=f"doc2query:{dataset}"):
            full_text = get_document_text_for_generation(doc)
            batch.append((doc_id, full_text))

            if len(batch) >= batch_size:
                _run_and_write_batch(
                    batch=batch,
                    generator=generator,
                    max_input_chars=max_input_chars,
                    max_new_tokens=max_new_tokens,
                    task_type=task_type,
                    dataset=dataset,
                    cost_tracker=cost_tracker,
                    out=out,
                )
                batch = []

        if batch:
            _run_and_write_batch(
                batch=batch,
                generator=generator,
                max_input_chars=max_input_chars,
                max_new_tokens=max_new_tokens,
                task_type=task_type,
                dataset=dataset,
                cost_tracker=cost_tracker,
                out=out,
            )

    cost_tracker.save(cost_path)
    print(f"[doc2query] cost/usage summary: {cost_tracker.summary()}")
    print(f"[doc2query] cost/usage saved: {cost_path}")
    print(f"[doc2query] complete for dataset={dataset}")
    return "finished"


def _run_and_write_batch(
    batch,
    generator,
    max_input_chars: int,
    max_new_tokens: int,
    task_type: str,
    dataset: str,
    cost_tracker: CostTracker,
    out,
) -> None:
    batch_doc_ids = [x[0] for x in batch]
    batch_texts = [x[1] for x in batch]

    try:
        batch_results = generate_doc2query_batch(
            generator=generator,
            full_texts=batch_texts,
            max_input_chars=max_input_chars,
            max_new_tokens=max_new_tokens,
            task_type=task_type,
            dataset=dataset,
            cost_tracker=cost_tracker,
        )
    except Exception as e:
        print(f"[doc2query] batch generation failed: {repr(e)}")
        batch_results = [{"generation_error": str(e)} for _ in batch]

    for doc_id, full_text, result in zip(batch_doc_ids, batch_texts, batch_results):
        record = {
            "dataset": dataset,
            "task_type": task_type,
            "doc_id": doc_id,
            "code": full_text,
            "metadata": result,
        }
        out.write(json.dumps(record, ensure_ascii=False) + "\n")

    out.flush()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate Doc2Query-style detailed pseudo-queries for COIR corpus documents."
    )

    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument("--task_type", type=str, default=None)
    parser.add_argument("--gen_model", type=str, default=DEFAULT_GEN_MODEL)
    parser.add_argument(
        "--llm_backend",
        type=str,
        default="ida",
        choices=["ida", "local_hf"],
        help="ida=IDA API (default); local_hf=locally-downloaded transformers model.",
    )
    parser.add_argument(
        "--tokenizer_name",
        type=str,
        default=None,
        help="Only used with --llm_backend local_hf. Defaults to --gen_model.",
    )
    parser.add_argument(
        "--hf_token_env",
        type=str,
        default="HF_TOKEN",
        help="Only used with --llm_backend local_hf, for gated/private models.",
    )
    parser.add_argument("--output_dir", type=str, default="data/generated/doc2query")
    parser.add_argument("--max_docs", type=int, default=-1)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_input_chars", type=int, default=-1)
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=400,
        help="5 detailed queries need more headroom than a single short field.",
    )
    parser.add_argument("--force_regenerate", action="store_true")

    args = parser.parse_args()

    ensure_dir(args.output_dir)

    if args.datasets is None:
        if args.dataset is None:
            raise ValueError("Please provide either --dataset or --datasets")
        datasets: List[str] = [args.dataset]
    else:
        datasets = args.datasets

    print(f"[doc2query] generation model : {args.gen_model}")
    print(f"[doc2query] llm_backend      : {args.llm_backend}")
    print(f"[doc2query] output dir       : {args.output_dir}")
    print(f"[doc2query] datasets         : {datasets}")

    generator = load_generator(
        model_name=args.gen_model,
        backend=args.llm_backend,
        tokenizer_name=args.tokenizer_name,
        hf_token_env=args.hf_token_env,
    )
    print("[doc2query] generator loaded")

    finished, skipped, failed = [], [], []

    for dataset in datasets:
        try:
            status = generate_for_dataset(
                dataset=dataset,
                generator=generator,
                output_dir=args.output_dir,
                max_docs=args.max_docs,
                max_input_chars=args.max_input_chars,
                batch_size=args.batch_size,
                max_new_tokens=args.max_new_tokens,
                task_type_override=args.task_type,
                force_regenerate=args.force_regenerate,
            )
            if status == "skipped":
                skipped.append(dataset)
            else:
                finished.append(dataset)
        except Exception as e:
            print(f"[doc2query] FAILED dataset={dataset}: {repr(e)}")
            failed.append(dataset)

    print("\n" + "=" * 80)
    print("[doc2query] generation summary")
    print("=" * 80)
    print("finished:", finished)
    print("skipped :", skipped)
    print("failed  :", failed)


if __name__ == "__main__":
    main()
