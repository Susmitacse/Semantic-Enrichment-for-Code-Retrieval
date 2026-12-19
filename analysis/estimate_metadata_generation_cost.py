"""
Retroactive token-cost ESTIMATOR for metadata that was already generated
before cost tracking existed (data/generated/*_enriched_metadata.jsonl).

No usage was logged at generation time, so exact API cost cannot be recovered.
This script re-tokenizes the *reconstructed* prompt (using the same template
generate_metadata.py used: build_metadata_generation_prompt) and the *saved*
output (the metadata JSON, re-serialized) with a local HF tokenizer, to
approximate how many prompt/completion tokens were spent.

This is an ESTIMATE, not measured usage:
  - actual sampling/retries are unknown
  - the exact serialization the model produced may differ slightly from
    json.dumps(record["metadata"])
  - the tokenizer used here may differ slightly from the model's own tokenizer
    if --tokenizer_name isn't set to the exact serving tokenizer

Usage:
    python analysis/estimate_metadata_generation_cost.py \\
        --metadata_path data/generated/apps_enriched_metadata.jsonl \\
        --tokenizer_name Qwen/Qwen2.5-Coder-14B-Instruct

    python analysis/estimate_metadata_generation_cost.py \\
        --metadata_path data/generated/synthetic-text2sql_enriched_metadata.jsonl \\
        --output_path data/generated/synthetic-text2sql_metadata_cost_estimate.json
"""

import argparse
import json
import os

from tqdm import tqdm
from transformers import AutoTokenizer

from src.generation.metadata_prompts import build_metadata_generation_prompt
from src.utils.io_utils import save_json


DEFAULT_TOKENIZER = "Qwen/Qwen2.5-Coder-14B-Instruct"


def estimate(metadata_path: str, tokenizer_name: str) -> dict:
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=True)

    n_docs = 0
    n_generation_errors = 0
    total_prompt_tokens = 0
    total_completion_tokens = 0

    with open(metadata_path, "r", encoding="utf-8") as f:
        lines = [line for line in f if line.strip()]

    for line in tqdm(lines, desc=f"estimating: {os.path.basename(metadata_path)}"):
        record = json.loads(line)
        n_docs += 1

        metadata_obj = record.get("metadata", {})
        if isinstance(metadata_obj, dict) and "generation_error" in metadata_obj:
            n_generation_errors += 1
            continue

        prompt = build_metadata_generation_prompt(
            doc_text=record.get("code", ""),
            task_type=record.get("task_type", "text_to_code"),
            dataset=record.get("dataset", ""),
        )
        completion_text = json.dumps(metadata_obj, ensure_ascii=False)

        prompt_tokens = len(tokenizer(prompt, add_special_tokens=False)["input_ids"])
        completion_tokens = len(tokenizer(completion_text, add_special_tokens=False)["input_ids"])

        total_prompt_tokens += prompt_tokens
        total_completion_tokens += completion_tokens

    return {
        "metadata_path": metadata_path,
        "tokenizer_used_for_estimate": tokenizer_name,
        "n_docs": n_docs,
        "n_generation_errors": n_generation_errors,
        "estimated_prompt_tokens": total_prompt_tokens,
        "estimated_completion_tokens": total_completion_tokens,
        "estimated_total_tokens": total_prompt_tokens + total_completion_tokens,
        "note": (
            "ESTIMATE ONLY. No usage was logged when this metadata was originally "
            "generated. These counts are derived by re-tokenizing the reconstructed "
            "prompt template and the saved output text with a local tokenizer -- "
            "they approximate, but do not exactly reproduce, the original API usage."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Estimate token cost for already-generated metadata (no usage was logged)."
    )
    parser.add_argument("--metadata_path", type=str, required=True)
    parser.add_argument("--tokenizer_name", type=str, default=DEFAULT_TOKENIZER)
    parser.add_argument("--output_path", type=str, default=None)

    args = parser.parse_args()

    if not os.path.exists(args.metadata_path):
        raise FileNotFoundError(f"Metadata file not found: {args.metadata_path}")

    result = estimate(args.metadata_path, args.tokenizer_name)

    print(json.dumps(result, indent=2))

    output_path = args.output_path or (
        os.path.splitext(args.metadata_path)[0] + "_cost_estimate.json"
    )
    save_json(result, output_path)
    print(f"\n[save] cost estimate: {output_path}")


if __name__ == "__main__":
    main()
