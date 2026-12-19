"""
Metadata generation runner.

This file is the main controller for generating retrieval-oriented metadata
for COIR datasets.

It follows the COIR data-loading style:

    tasks = get_tasks(tasks=[dataset])
    corpus, queries, qrels = tasks[dataset]

The only custom part is that we generate metadata for each corpus document
and save it as:

    data/generated/<dataset>_enriched_metadata.jsonl

This file supports:
- one dataset:     python generate_metadata.py --dataset cosqa
- many datasets:  python generate_metadata.py --datasets apps cosqa synthetictext2sql
- automatic task type inference:
      apps              -> text_to_code
      cosqa             -> text_to_code
      synthetictext2sql -> text_to_sql
- resume behavior:
      if a JSONL file already exists, processed doc_ids are skipped
- dataset-level skip:
      if the JSONL already contains all corpus document ids, the dataset is skipped
- no input truncation by default:
      --max_input_chars -1
"""

import argparse
import json
import os
from typing import Any, Dict, List, Optional

from tqdm import tqdm
from coir.data_loader import get_tasks

from src.config import DEFAULT_GEN_MODEL
# from src.generation.generator import generate_metadata, load_generator

from src.generation.generator import (
    generate_metadata,
    generate_metadata_batch,
    load_generator,
)
from src.generation.metadata_schema import default_metadata
from src.utils.io_utils import ensure_dir


VALID_TASK_TYPES = [
    "text_to_code",
    "text_to_sql",
    "text_to_text",
    "code_to_code",
    "code_to_text",
    "text_qa",
]



def infer_task_type(dataset: str) -> str:
    """
    Infer metadata-generation prompt type from the COIR dataset name.

    This avoids needing a separate task registry file while still allowing
    automatic prompt selection.

    Current mapping:
        apps              -> text_to_code
        cosqa             -> text_to_code
        synthetictext2sql -> text_to_sql

    If an unknown dataset is used, we default to text_to_code because your
    current experiments are mostly text/problem-to-code retrieval.
    """
    name = dataset.lower().replace("_", "").replace("-", "")

    if name in {"apps", "appsretrieval"}:
        return "text_to_code"

    if name in {"cosqa", "cosqaretrieval"}:
        return "text_to_code"

    if name in {
        "synthetictext2sql",
        "synthetictexttosql",
        "text2sql",
        "spider",
    }:
        return "text_to_sql"

    return "text_to_code"



    

def build_output_path(output_dir: str, dataset: str) -> str:
    """
    Build output JSONL path for one dataset.

    Example:
        dataset = "cosqa"
        output_dir = "data/generated"

    Output:
        data/generated/cosqa_enriched_metadata.jsonl
    """
    return os.path.join(output_dir, f"{dataset}_enriched_metadata.jsonl")


def get_document_text_for_generation(doc: Dict[str, Any]) -> str:
    """
    Convert one COIR corpus document into text for metadata generation.

    COIR/BEIR corpus documents usually contain:
        doc["title"]
        doc["text"]

    For code retrieval datasets, doc["text"] is usually the code/document.
    For SQL datasets, doc["text"] may contain SQL/schema/database context.

    We use both title and text if both are available.
    """
    title = (doc.get("title") or "").strip()
    text = (doc.get("text") or "").strip()

    if title and text:
        return f"Title:\n{title}\n\nContent:\n{text}"

    return text or title


def load_done_ids(output_path: str) -> set:
    """
    doc_ids already present AND successfully generated (no generation_error)
    in an existing metadata JSONL file.

    Error records are deliberately excluded so a rerun retries them instead of
    treating them as permanently done -- IDA occasionally 503s mid-run (model
    cold start / restart) and a naive "doc_id already in file" check would
    otherwise silently poison the resume logic (same bug found and fixed in
    doc2query_runner.py's load_done_doc_ids; this runner had the same bug).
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


def purge_error_records(output_path: str) -> int:
    """
    Rewrite the output file keeping only successfully-generated records.

    load_done_ids() already excludes generation_error records so they get
    retried, but the file is opened in append mode -- without this purge, a
    retried doc_id would end up with two lines in the file (the stale error
    record plus the new successful one). Called once before resuming.
    """
    if not os.path.exists(output_path):
        return 0

    kept_lines = []
    removed = 0

    with open(output_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue

            try:
                obj = json.loads(line)
            except Exception:
                kept_lines.append(line)
                continue

            metadata_obj = obj.get("metadata", {})
            if isinstance(metadata_obj, dict) and "generation_error" in metadata_obj:
                removed += 1
                continue

            kept_lines.append(line)

    if removed:
        with open(output_path, "w", encoding="utf-8") as f:
            f.writelines(kept_lines)

    return removed


def load_coir_dataset(dataset: str):
    """
    Load one COIR dataset using the official COIR data loader.
    """
    tasks = get_tasks(tasks=[dataset])

    if dataset not in tasks:
        raise ValueError(
            f"Dataset '{dataset}' could not be loaded. "
            f"Loaded keys: {list(tasks.keys())}"
        )

    return tasks[dataset]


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
    Generate metadata for one dataset.

    Returns:
        "finished" if generation ran
        "skipped" if dataset was already complete
    """
    output_path = build_output_path(output_dir, dataset)

    task_type = task_type_override or infer_task_type(dataset)

    corpus, queries, qrels = load_coir_dataset(dataset)

    print("\n" + "=" * 80)
    print(f"[metadata] dataset      : {dataset}")
    print(f"[metadata] task_type    : {task_type}")
    print(f"[metadata] corpus size  : {len(corpus)}")
    print(f"[metadata] queries size : {len(queries)}")
    print(f"[metadata] qrels size   : {len(qrels)}")
    print(f"[metadata] output path  : {output_path}")
    print("=" * 80)

    if force_regenerate and os.path.exists(output_path):
        print(f"[metadata] force_regenerate=True, deleting old file: {output_path}")
        os.remove(output_path)

    done_ids = load_done_ids(output_path)

    if len(done_ids) >= len(corpus):
        print(f"[metadata] skipping {dataset}: metadata already complete")
        print(f"[metadata] processed docs: {len(done_ids)} / {len(corpus)}")
        return "skipped"

    if done_ids:
        purged = purge_error_records(output_path)
        if purged:
            print(f"[metadata] purged {purged} stale generation_error record(s), they will be retried")
        print(f"[metadata] resuming {dataset}: {len(done_ids)} docs already processed")
    else:
        print(f"[metadata] starting {dataset} from scratch")

    items = list(corpus.items())

    if max_docs > 0:
        items = items[:max_docs]
        print(f"[metadata] max_docs active: generating/checking first {max_docs} docs")


    items = [(doc_id, doc) for doc_id, doc in items if doc_id not in done_ids]

    # if batch_size > 0:
    #     items = items[:batch_size]
    #     print(f"[metadata] batch_size active: processing next {len(items)} unprocessed docs")    



    # with open(output_path, "a", encoding="utf-8") as out:
    #     for idx, (doc_id, doc) in enumerate(tqdm(items, total=len(items), desc=f"metadata:{dataset}")):
    #         if doc_id in done_ids:
    #             continue
    
    #         full_text = get_document_text_for_generation(doc)
    
    #         try:
    #             metadata = generate_metadata(
    #                 generator=generator,
    #                 full_text=full_text,
    #                 max_input_chars=max_input_chars,
    #                 max_new_tokens=max_new_tokens,
    #                 task_type=task_type,
    #                 dataset=dataset,
    #             )

    #         except Exception as e:
    #             print(f"[metadata] generation failed at index={idx}, doc_id={doc_id}: {repr(e)}")
    #             metadata = {
    #                 "generation_error": str(e)
    #             }

    #         record = {
    #             "dataset": dataset,
    #             "task_type": task_type,
    #             "doc_id": doc_id,
    #             "code": full_text,
    #             "metadata": metadata,
    #         }
    
    #         out.write(json.dumps(record, ensure_ascii=False) + "\n")
    #         out.flush()

    with open(output_path, "a", encoding="utf-8") as out:

        batch = []

        for doc_id, doc in tqdm(items, total=len(items), desc=f"metadata:{dataset}"):

            if doc_id in done_ids:
                continue
    
            full_text = get_document_text_for_generation(doc)
    
            batch.append((doc_id, full_text))
    
            if len(batch) >= batch_size:
    
                batch_doc_ids = [x[0] for x in batch]
                batch_texts = [x[1] for x in batch]
    
                try:
    
                    batch_metadata = generate_metadata_batch(
                        generator=generator,
                        full_texts=batch_texts,
                        max_input_chars=max_input_chars,
                        max_new_tokens=max_new_tokens,
                        task_type=task_type,
                        dataset=dataset,
                    )
    
                except Exception as e:
    
                    print(f"[metadata] batch generation failed: {repr(e)}")
    
                    batch_metadata = [
                        {"generation_error": str(e)}
                        for _ in batch
                    ]
    
                for doc_id, full_text, metadata in zip(
                    batch_doc_ids,
                    batch_texts,
                    batch_metadata,
                ):
    
                    record = {
                        "dataset": dataset,
                        "task_type": task_type,
                        "doc_id": doc_id,
                        "code": full_text,
                        "metadata": metadata,
                    }
    
                    out.write(json.dumps(record, ensure_ascii=False) + "\n")
    
                out.flush()
    
                batch = []
    
        if batch:
    
            batch_doc_ids = [x[0] for x in batch]
            batch_texts = [x[1] for x in batch]
    
            try:
    
                batch_metadata = generate_metadata_batch(
                    generator=generator,
                    full_texts=batch_texts,
                    max_input_chars=max_input_chars,
                    max_new_tokens=max_new_tokens,
                    task_type=task_type,
                    dataset=dataset,
                )
    
            except Exception as e:
    
                print(f"[metadata] final batch generation failed: {repr(e)}")
    
                batch_metadata = [
                    {"generation_error": str(e)}
                    for _ in batch
                ]
    
            for doc_id, full_text, metadata in zip(
                batch_doc_ids,
                batch_texts,
                batch_metadata,
            ):
    
                record = {
                    "dataset": dataset,
                    "task_type": task_type,
                    "doc_id": doc_id,
                    "code": full_text,
                    "metadata": metadata,
                }
    
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
    
            out.flush()
            
    print(f"[metadata] complete for dataset={dataset}")
    return "finished"


def main() -> None:
    """
    CLI entry point for metadata generation.

    Example commands:

        python generate_metadata.py --dataset cosqa

        python generate_metadata.py \\
          --dataset synthetictext2sql \\
          --task_type text_to_sql

        python generate_metadata.py \\
          --datasets apps cosqa synthetictext2sql
    """
    parser = argparse.ArgumentParser(
        description="Generate retrieval-oriented metadata/comments for COIR corpus documents."
    )

    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Single COIR dataset name, e.g., apps, cosqa, synthetictext2sql.",
    )

    parser.add_argument(
        "--datasets",
        nargs="+",
        default=None,
        help="Multiple COIR dataset names, e.g., apps cosqa synthetictext2sql.",
    )

    parser.add_argument(
        "--task_type",
        type=str,
        default=None,
        choices=VALID_TASK_TYPES,
        help=(
            "Optional prompt/task type override. "
            "If omitted, it is inferred from the dataset name."
        ),
    )

    parser.add_argument(
        "--gen_model",
        type=str,
        default=DEFAULT_GEN_MODEL,
        help="HuggingFace model used for metadata generation.",
    )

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

    parser.add_argument(
        "--output_dir",
        type=str,
        default="data/generated",
        help="Directory where metadata JSONL files will be saved.",
    )

    parser.add_argument(
        "--max_docs",
        type=int,
        default=-1,
        help="Generate only first N docs for testing. Use -1 for all docs.",
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=16,
        help="Process next N unprocessed documents in this run.",
    )

    parser.add_argument(
        "--max_input_chars",
        type=int,
        default=-1,
        help="Max input characters sent to the model. Use -1 for no truncation.",
    )

    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=500,
        help=(
            "Max new tokens for metadata output. "
            "Default 500 matches the APPS setting that worked well."
        ),
    )

    parser.add_argument(
        "--force_regenerate",
        action="store_true",
        help="Delete existing metadata file and regenerate from scratch.",
    )

    args = parser.parse_args()

    ensure_dir(args.output_dir)

    if args.datasets is None:
        if args.dataset is None:
            raise ValueError("Please provide either --dataset or --datasets")
        datasets: List[str] = [args.dataset]
    else:
        datasets = args.datasets

    print(f"[metadata] generation model : {args.gen_model}")
    print(f"[metadata] llm_backend      : {args.llm_backend}")
    print(f"[metadata] output dir       : {args.output_dir}")
    print(f"[metadata] datasets         : {datasets}")
    print(f"[metadata] task override    : {args.task_type}")

    generator = load_generator(
        model_name=args.gen_model,
        backend=args.llm_backend,
        tokenizer_name=args.tokenizer_name,
        hf_token_env=args.hf_token_env,
    )
    print("[metadata] generator loaded")

    finished = []
    skipped = []
    failed = []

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
            print(f"[metadata] FAILED dataset={dataset}: {repr(e)}")
            failed.append(dataset)

    print("\n" + "=" * 80)
    print("[metadata] generation summary")
    print("=" * 80)
    print("finished:", finished)
    print("skipped :", skipped)
    print("failed  :", failed)


if __name__ == "__main__":
    main()










# """
# Metadata generation runner.

# Loads COIR data using get_tasks(tasks=[dataset]), generates metadata for each
# corpus document, and saves JSONL to data/generated/<dataset>_enriched_metadata.jsonl.

# It resumes existing files and skips a dataset when the output is already complete.
# """

# import argparse
# import json
# import os
# from typing import Any, Dict, List, Optional

# from coir.data_loader import get_tasks
# from tqdm import tqdm

# from src.config import DEFAULT_GEN_MODEL
# from src.generation.generator import generate_metadata, load_generator
# from src.generation.metadata_schema import default_metadata
# from src.utils.io_utils import ensure_dir


# def infer_task_type(dataset: str) -> str:
#     """Infer prompt type from dataset name. Override with --task_type if needed."""
#     name = dataset.lower().replace("_", "").replace("-", "")
#     if "sql" in name or "spider" in name:
#         return "text_to_sql"
#     return "text_to_code"


# def build_output_path(output_dir: str, dataset: str) -> str:
#     return os.path.join(output_dir, f"{dataset}_enriched_metadata.jsonl")


# def get_document_text_for_generation(doc: Dict[str, Any]) -> str:
#     """Build the source text sent to the metadata-generation LLM."""
#     title = (doc.get("title") or "").strip()
#     text = (doc.get("text") or "").strip()
#     if title and text:
#         return f"Title:\n{title}\n\nContent:\n{text}"
#     return text or title


# def load_done_ids(output_path: str) -> set:
#     """Return doc_ids already present in an existing metadata JSONL file."""
#     done_ids = set()
#     if os.path.exists(output_path):
#         with open(output_path, "r", encoding="utf-8") as f:
#             for line in f:
#                 try:
#                     done_ids.add(json.loads(line)["doc_id"])
#                 except Exception:
#                     continue
#     return done_ids


# def load_coir_dataset(dataset: str):
#     """Load a COIR dataset using the standard COIR loader."""
#     tasks = get_tasks(tasks=[dataset])
#     if dataset not in tasks:
#         raise ValueError(
#             f"Dataset '{dataset}' could not be loaded. Loaded keys: {list(tasks.keys())}"
#         )
#     return tasks[dataset]


# def generate_for_dataset(
#     dataset: str,
#     generator,
#     output_dir: str,
#     max_docs: int,
#     max_input_chars: int,
#     max_new_tokens: int,
#     task_type_override: Optional[str] = None,
#     force_regenerate: bool = False,
# ) -> str:
#     """Generate metadata for one dataset. Returns 'finished' or 'skipped'."""
#     output_path = build_output_path(output_dir, dataset)
#     task_type = task_type_override or infer_task_type(dataset)

#     corpus, queries, qrels = load_coir_dataset(dataset)

#     print("\n" + "=" * 80)
#     print(f"[metadata] dataset={dataset}")
#     print(f"[metadata] task_type={task_type}")
#     print(f"[metadata] corpus={len(corpus)} queries={len(queries)} qrels={len(qrels)}")
#     print(f"[metadata] output_path={output_path}")
#     print("=" * 80)

#     if force_regenerate and os.path.exists(output_path):
#         print(f"[metadata] force_regenerate=True; deleting {output_path}")
#         os.remove(output_path)

#     done_ids = load_done_ids(output_path)

#     if max_docs <= 0 and len(done_ids) >= len(corpus):
#         print(f"[metadata] skipping {dataset}: metadata already complete")
#         print(f"[metadata] done_docs={len(done_ids)} corpus_size={len(corpus)}")
#         return "skipped"

#     print(f"[metadata] already processed docs: {len(done_ids)}")

#     items = list(corpus.items())
#     if max_docs > 0:
#         items = items[:max_docs]

#     with open(output_path, "a", encoding="utf-8") as out:
#         for doc_id, doc in tqdm(items, total=len(items), desc=f"metadata:{dataset}"):
#             if doc_id in done_ids:
#                 continue

#             full_text = get_document_text_for_generation(doc)

#             try:
#                 metadata = generate_metadata(
#                     generator=generator,
#                     full_text=full_text,
#                     max_input_chars=max_input_chars,
#                     max_new_tokens=max_new_tokens,
#                     task_type=task_type,
#                     dataset=dataset,
#                 )
#             except Exception as e:
#                 metadata = default_metadata()
#                 metadata["what_it_does"]["high_level"] = f"GENERATION_ERROR: {str(e)}"
#                 metadata["retrieval_text"] = metadata["what_it_does"]["high_level"]

#             record = {
#                 "dataset": dataset,
#                 "task_type": task_type,
#                 "doc_id": doc_id,
#                 "code": full_text,
#                 "metadata": metadata,
#             }

#             out.write(json.dumps(record, ensure_ascii=False) + "\n")
#             out.flush()

#     print(f"[metadata] complete for dataset={dataset}")
#     return "finished"


# def main() -> None:
#     parser = argparse.ArgumentParser(
#         description="Generate retrieval-oriented metadata/comments for COIR corpus documents."
#     )
#     parser.add_argument("--dataset", type=str, default=None)
#     parser.add_argument("--datasets", nargs="+", default=None)
#     parser.add_argument("--task_type", type=str, default=None)
#     parser.add_argument("--gen_model", type=str, default=DEFAULT_GEN_MODEL)
#     parser.add_argument("--output_dir", type=str, default="data/generated")
#     parser.add_argument("--max_docs", type=int, default=-1)
#     parser.add_argument("--max_input_chars", type=int, default=-1)
#     parser.add_argument("--max_new_tokens", type=int, default=500)
#     parser.add_argument("--force_regenerate", action="store_true")

#     args = parser.parse_args()
#     ensure_dir(args.output_dir)

#     if args.datasets is None:
#         if args.dataset is None:
#             raise ValueError("Please provide either --dataset or --datasets")
#         datasets: List[str] = [args.dataset]
#     else:
#         datasets = args.datasets

#     print(f"[metadata] gen_model={args.gen_model}")
#     print(f"[metadata] output_dir={args.output_dir}")
#     print(f"[metadata] datasets={datasets}")

#     generator = load_generator(args.gen_model)
#     print("[metadata] generator loaded")

#     finished, skipped, failed = [], [], []
#     for dataset in datasets:
#         try:
#             status = generate_for_dataset(
#                 dataset=dataset,
#                 generator=generator,
#                 output_dir=args.output_dir,
#                 max_docs=args.max_docs,
#                 max_input_chars=args.max_input_chars,
#                 max_new_tokens=args.max_new_tokens,
#                 task_type_override=args.task_type,
#                 force_regenerate=args.force_regenerate,
#             )
#             if status == "skipped":
#                 skipped.append(dataset)
#             else:
#                 finished.append(dataset)
#         except Exception as e:
#             print(f"[metadata] failed dataset={dataset}: {repr(e)}")
#             failed.append(dataset)

#     print("\n[metadata] all requested metadata generation complete")
#     print("finished:", finished)
#     print("skipped :", skipped)
#     print("failed  :", failed)


# if __name__ == "__main__":
#     main()


