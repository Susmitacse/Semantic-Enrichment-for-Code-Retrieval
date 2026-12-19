#!/bin/bash
# All first-stage retrieval runs for the two added code-specific encoders
# (Salesforce/SFR-Embedding-Code-400M_R, nomic-ai/CodeRankEmbed) on apps and
# synthetic-text2sql -- the same set the other 4 retrievers have:
#   1. main representations: code, metadata, metadata_tags, metadata_code,
#      metadata_tags_code        -> retrieval_results/<dataset>/<name>/
#   2. RRF(metadata, code) and RRF(metadata+tags, code)
#                                -> retrieval_results/<dataset>/rrf/<name>/
#   3. single-field ablation, field alone and field + code
#                                -> retrieval_results/field_ablation/<dataset>/<name>/
#
# Needs a GPU and the coir-eval package. BATCH_SIZE sets the starting encoder
# batch size (default 32), halved automatically on CUDA OOM down to 1.
# Set ONLY_RETRIEVERS (e.g. "coderankembed") to run a subset.
#
# Usage: scripts/run_code_retrievers.sh
set -uo pipefail
cd "$(dirname "$0")/.."

declare -A METADATA_PATHS=(
  [apps]=data/text_to_code/apps_w_io/apps_enriched_metadata.jsonl
  [synthetic-text2sql]=data/text_to_code/synthetic-text2sql_enriched_metadata.jsonl
)
# name|encoder_model
MODELS=(
  "sfr-code-400m|Salesforce/SFR-Embedding-Code-400M_R"
  "coderankembed|nomic-ai/CodeRankEmbed"
)

mkdir -p logs/code_retrievers
FAILED=()

# run <log> <results_dir> <dataset> <model> <retriever> <reps...>
run() {
  local LOG="$1" RESULTS="$2" DATASET="$3" MODEL="$4" RETRIEVER="$5"
  shift 5
  echo "[$(date '+%F %T')] ${DATASET} ${MODEL} ${RETRIEVER}: $* -> ${LOG}"
  local BS=${BATCH_SIZE:-32}
  while true; do
    echo "  batch_size=${BS}"
    if python retrieve.py \
      --dataset "$DATASET" \
      --metadata_path "${METADATA_PATHS[$DATASET]}" \
      --encoder_model "$MODEL" \
      --retriever "$RETRIEVER" \
      --representation "$@" \
      --no_per_query_timing \
      --batch_size "$BS" \
      --results_dir "$RESULTS" \
      > "$LOG" 2>&1; then
      return 0
    fi
    if grep -q "OutOfMemoryError\|CUDA out of memory" "$LOG" && [ "$BS" -gt 1 ]; then
      BS=$((BS / 2))
      echo "  CUDA OOM -> retrying with batch_size=${BS}"
      continue
    fi
    echo "  FAILED (see ${LOG})"
    FAILED+=("$(basename "$LOG" .log)")
    return 1
  done
}

for ENTRY in "${MODELS[@]}"; do
  IFS="|" read -r NAME MODEL <<< "$ENTRY"
  if [ -n "${ONLY_RETRIEVERS:-}" ] && [[ " ${ONLY_RETRIEVERS} " != *" ${NAME} "* ]]; then
    continue
  fi
  for DATASET in apps synthetic-text2sql; do
    run "logs/code_retrievers/${DATASET}_${NAME}_main.log" "retrieval_results/${DATASET}/${NAME}" \
      "$DATASET" "$MODEL" dense code metadata metadata_tags metadata_code metadata_tags_code
    run "logs/code_retrievers/${DATASET}_${NAME}_rrf.log" "retrieval_results/${DATASET}/rrf/${NAME}" \
      "$DATASET" "$MODEL" rrf metadata_code metadata_tags_code
  done
done

echo "[$(date '+%F %T')] main + rrf done. failed: ${FAILED[*]:-none}"

# Field ablation (field alone, then field + code) for the same two encoders.
ONLY_RETRIEVERS="${ONLY_RETRIEVERS:-sfr-code-400m coderankembed}" scripts/run_field_ablation.sh only code

# Significance tests, tables and heatmaps (NDCG@10, Recall@100, Recall@1000).
scripts/analyze_code_retrievers.sh
