#!/bin/bash
# Run first-stage retrieval for a dataset, over one or more text representations.
#
# Usage:
#   scripts/run_retrieval.sh <dataset> <metadata_path> <encoder_model> [retriever] [mode...]
#
# retriever: dense (default) | sparse | rrf | rrf_dense_sparse | hyde | hyde_rrf_dense_sparse
# mode (--representation values, space-separated, any number):
#   code                metadata_code            (= code_only, metadata_plus_code retrieval modes)
#   metadata             metadata_tags_code
#   metadata_tags        doc2query
#   metadata_no_queries  doc2query_code
#   (rrf only accepts metadata_code / metadata_tags_code / doc2query_code)
#
# Examples:
#   scripts/run_retrieval.sh apps data/text_to_code/apps_w_io/apps_enriched_metadata.jsonl intfloat/e5-base-v2
#   scripts/run_retrieval.sh apps data/text_to_code/apps_w_io/apps_enriched_metadata.jsonl \
#     intfloat/e5-base-v2 dense code metadata metadata_code metadata_tags_code
#   scripts/run_retrieval.sh apps data/text_to_code/apps_w_io/apps_enriched_metadata.jsonl \
#     intfloat/e5-base-v2 sparse code metadata_code
set -euo pipefail

DATASET="${1:?Usage: $0 <dataset> <metadata_path> <encoder_model> [retriever] [mode...]}"
METADATA_PATH="${2:?metadata_path required}"
ENCODER_MODEL="${3:?encoder_model required}"
RETRIEVER="${4:-dense}"
shift $(( $# >= 4 ? 4 : $# ))
MODES=("$@")
if [ ${#MODES[@]} -eq 0 ]; then
  MODES=(code metadata metadata_code)
fi

SAFE_MODEL="${ENCODER_MODEL//\//__}"
RESULTS_DIR="retrieval_results/${DATASET}/${RETRIEVER}_${SAFE_MODEL}"

python retrieve.py \
  --dataset "$DATASET" \
  --metadata_path "$METADATA_PATH" \
  --encoder_model "$ENCODER_MODEL" \
  --retriever "$RETRIEVER" \
  --representation "${MODES[@]}" \
  --results_dir "$RESULTS_DIR"
