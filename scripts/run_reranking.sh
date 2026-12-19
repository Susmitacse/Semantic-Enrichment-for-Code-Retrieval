#!/bin/bash
# Rerank first-stage retrieval results with a pointwise LLM yes/no judge.
#
# Usage:
#   scripts/run_reranking.sh <dataset> <metadata_path> <first_stage_results> [mode...]
#
# mode (--mode values, space-separated, any number): code_only | code_metadata | code_metadata_tags
#   code_only        -> reranker sees only the candidate code/document
#   code_metadata    -> reranker also sees the generated metadata
#   code_metadata_tags -> reranker also sees metadata + tags
#
# Env: IDA_LLM_API_KEY must be set. Override LLM_MODEL/TOKENIZER_NAME/BATCH_SIZE
# as env vars if needed.
#
# Examples:
#   scripts/run_reranking.sh apps data/text_to_code/apps_w_io/apps_enriched_metadata.jsonl \
#     retrieval_results/apps/e5-base/apps_metadata_plus_code_intfloat__e5-base-v2_ranked_results.json
#   scripts/run_reranking.sh apps data/text_to_code/apps_w_io/apps_enriched_metadata.jsonl \
#     retrieval_results/apps/e5-base/apps_metadata_plus_code_intfloat__e5-base-v2_ranked_results.json \
#     code_only code_metadata
set -euo pipefail

DATASET="${1:?Usage: $0 <dataset> <metadata_path> <first_stage_results> [mode...]}"
METADATA_PATH="${2:?metadata_path required}"
FIRST_STAGE_RESULTS="${3:?first_stage_results path required}"
shift $(( $# >= 3 ? 3 : $# ))
MODES=("$@")
if [ ${#MODES[@]} -eq 0 ]; then
  MODES=(code_only)
fi

LLM_MODEL="${LLM_MODEL:-qwen-2.5-coder-7b-instruct}"
TOKENIZER_NAME="${TOKENIZER_NAME:-Qwen/Qwen2.5-Coder-7B-Instruct}"
BATCH_SIZE="${BATCH_SIZE:-100}"

python rerank.py \
  --dataset "$DATASET" \
  --metadata_path "$METADATA_PATH" \
  --first_stage_results "$FIRST_STAGE_RESULTS" \
  --mode "${MODES[@]}" \
  --llm_backend ida \
  --llm_model "$LLM_MODEL" \
  --tokenizer_name "$TOKENIZER_NAME" \
  --top_k_in 100 --top_k_out 100 --batch_size "$BATCH_SIZE" \
  --results_dir "results/reranking/llm_pointwise/${DATASET}"
