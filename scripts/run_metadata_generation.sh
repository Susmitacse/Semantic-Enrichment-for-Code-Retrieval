#!/bin/bash
# Generate LLM metadata for a dataset's corpus documents.
#
# Usage:
#   scripts/run_metadata_generation.sh <dataset> [output_dir] [gen_model]
#
# Examples:
#   scripts/run_metadata_generation.sh apps
#   scripts/run_metadata_generation.sh synthetic-text2sql data/text_to_code
#
# Resumable: reruns only pick up documents that are missing or previously
# failed (see src/generation/metadata_runner.py). Requires IDA_LLM_API_KEY.
set -euo pipefail

DATASET="${1:?Usage: $0 <dataset> [output_dir] [gen_model]}"
OUTPUT_DIR="${2:-data/text_to_code/${DATASET}}"
GEN_MODEL="${3:-qwen-2.5-coder-14b-instruct}"

python generate_metadata.py \
  --dataset "$DATASET" \
  --gen_model "$GEN_MODEL" \
  --output_dir "$OUTPUT_DIR" \
  --max_input_chars -1 \
  --max_new_tokens 500
