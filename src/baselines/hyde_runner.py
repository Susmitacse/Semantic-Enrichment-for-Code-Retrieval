"""
HyDE (Hypothetical Document Embeddings) generation runner.

For each query in a dataset's evaluation split, asks the generation LLM to write a
plausible code/SQL solution to that query (real code/SQL, not a description of it).
This is pre-generated and cached per query_id so retrieval time only has to embed an
already-generated hypothetical document against the existing code_only corpus index
-- no LLM calls happen during retrieval itself.

Output: data/generated/hyde/<dataset>_hyde.jsonl
    {"dataset":, "query_id":, "query_text":, "hypothetical_code":}

Resumable: existing query_ids are skipped on rerun.
"""

import argparse
import json
import os
from typing import List, Optional, Set

from tqdm import tqdm

from src.config import DEFAULT_GEN_MODEL
from src.generation.generator import generate_hyde_code_batch, load_generator
from src.generation.metadata_runner import infer_task_type, load_coir_dataset
from src.utils.cost_tracking import CostTracker
from src.utils.io_utils import ensure_dir


def build_output_path(output_dir: str, dataset: str) -> str:
    return os.path.join(output_dir, f"{dataset}_hyde.jsonl")


def build_cost_path(output_dir: str, dataset: str) -> str:
    return os.path.join(output_dir, f"{dataset}_hyde_cost.json")


def load_done_query_ids(output_path: str) -> Set[str]:
    """
    query_ids already present AND successfully generated (non-empty
    hypothetical_code) in an existing HyDE JSONL file.

    Failed generations are excluded so a rerun retries them instead of
    treating them as permanently done -- IDA occasionally 503s mid-run (model
    cold start / restart); see the equivalent fix in doc2query_runner.py for
    the incident that made this necessary.
    """
    done: Set[str] = set()

    if os.path.exists(output_path):
        with open(output_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                    if "query_id" in obj and str(obj.get("hypothetical_code", "")).strip():
                        done.add(obj["query_id"])
                except Exception:
                    continue

    return done


def generate_for_dataset(
    dataset: str,
    generator,
    output_dir: str,
    max_queries: int,
    batch_size: int,
    max_new_tokens: int,
    task_type_override: Optional[str] = None,
    force_regenerate: bool = False,
) -> str:
    """
    Generate HyDE hypothetical documents for one dataset's queries.

    Returns "finished" if generation ran, "skipped" if already complete.
    """
    output_path = build_output_path(output_dir, dataset)
    cost_path = build_cost_path(output_dir, dataset)

    task_type = task_type_override or infer_task_type(dataset)

    _corpus, queries, _qrels = load_coir_dataset(dataset)

    print("\n" + "=" * 80)
    print(f"[hyde] dataset      : {dataset}")
    print(f"[hyde] task_type    : {task_type}")
    print(f"[hyde] query count  : {len(queries)}")
    print(f"[hyde] output path  : {output_path}")
    print("=" * 80)

    if force_regenerate and os.path.exists(output_path):
        print(f"[hyde] force_regenerate=True, deleting old file: {output_path}")
        os.remove(output_path)

    done_ids = load_done_query_ids(output_path)

    if len(done_ids) >= len(queries):
        print(f"[hyde] skipping {dataset}: hyde generation already complete")
        print(f"[hyde] processed queries: {len(done_ids)} / {len(queries)}")
        return "skipped"

    if done_ids:
        print(f"[hyde] resuming {dataset}: {len(done_ids)} queries already processed")
    else:
        print(f"[hyde] starting {dataset} from scratch")

    items = list(queries.items())

    if max_queries > 0:
        items = items[:max_queries]
        print(f"[hyde] max_queries active: generating/checking first {max_queries} queries")

    items = [(qid, qtext) for qid, qtext in items if qid not in done_ids]

    cost_tracker = CostTracker(name=f"hyde:{dataset}")

    with open(output_path, "a", encoding="utf-8") as out:
        for start in tqdm(range(0, len(items), batch_size), desc=f"hyde:{dataset}"):
            batch = items[start:start + batch_size]
            batch_qids = [x[0] for x in batch]
            batch_qtexts = [x[1] for x in batch]

            try:
                batch_hypotheticals = generate_hyde_code_batch(
                    generator=generator,
                    query_texts=batch_qtexts,
                    max_new_tokens=max_new_tokens,
                    task_type=task_type,
                    dataset=dataset,
                    cost_tracker=cost_tracker,
                )
            except Exception as e:
                print(f"[hyde] batch generation failed: {repr(e)}")
                batch_hypotheticals = ["" for _ in batch]

            for qid, qtext, hyp in zip(batch_qids, batch_qtexts, batch_hypotheticals):
                record = {
                    "dataset": dataset,
                    "query_id": qid,
                    "query_text": qtext,
                    "hypothetical_code": hyp,
                }
                out.write(json.dumps(record, ensure_ascii=False) + "\n")

            out.flush()

    cost_tracker.save(cost_path)
    print(f"[hyde] cost/usage summary: {cost_tracker.summary()}")
    print(f"[hyde] cost/usage saved: {cost_path}")
    print(f"[hyde] complete for dataset={dataset}")
    return "finished"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate HyDE hypothetical code/SQL per query for COIR datasets."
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
    parser.add_argument("--output_dir", type=str, default="data/generated/hyde")
    parser.add_argument("--max_queries", type=int, default=-1)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=512,
        help="A full hypothetical solution needs more headroom than a metadata field.",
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

    print(f"[hyde] generation model : {args.gen_model}")
    print(f"[hyde] llm_backend      : {args.llm_backend}")
    print(f"[hyde] output dir       : {args.output_dir}")
    print(f"[hyde] datasets         : {datasets}")

    generator = load_generator(
        model_name=args.gen_model,
        backend=args.llm_backend,
        tokenizer_name=args.tokenizer_name,
        hf_token_env=args.hf_token_env,
    )
    print("[hyde] generator loaded")

    finished, skipped, failed = [], [], []

    for dataset in datasets:
        try:
            status = generate_for_dataset(
                dataset=dataset,
                generator=generator,
                output_dir=args.output_dir,
                max_queries=args.max_queries,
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
            print(f"[hyde] FAILED dataset={dataset}: {repr(e)}")
            failed.append(dataset)

    print("\n" + "=" * 80)
    print("[hyde] generation summary")
    print("=" * 80)
    print("finished:", finished)
    print("skipped :", skipped)
    print("failed  :", failed)


if __name__ == "__main__":
    main()
