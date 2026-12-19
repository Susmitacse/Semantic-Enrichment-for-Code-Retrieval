#!/bin/bash
# First-stage retrieval ablation over individual metadata field groups, for
# all 6 retrievers (e5-base, jina-code-0.5b, bge-m3, BM25, SFR-Code-400M,
# CodeRankEmbed) on apps and
# synthetic-text2sql. Field groups are defined per dataset under
# `field_groups` in src/retrievers/configs/retrieval_fields.yaml:
#   apps:               what_it_does, input_output, query_variants, tags
#   synthetic-text2sql: what_it_does, query_variants, database_elements, operation_tags
#
# Usage:
#   scripts/run_field_ablation.sh [variant...]
# variant: only (field alone, default) | code (field + code) -- runs every
# listed variant, in order, across all datasets/retrievers.
#
# Results: retrieval_results/field_ablation/<dataset>/<retriever>/
# Summarize: python analysis/summarize_field_ablation.py
# Set ONLY_RETRIEVERS (space-separated names, e.g. "jina-0.5 bge-m3") to run a subset.
# BATCH_SIZE sets the starting encoder batch size (default 32); it is halved
# automatically on CUDA OOM, down to 1.
set -uo pipefail

VARIANTS=("$@")
if [ ${#VARIANTS[@]} -eq 0 ]; then
  VARIANTS=(only)
fi

declare -A METADATA_PATHS=(
  [apps]=data/text_to_code/apps_w_io/apps_enriched_metadata.jsonl
  [synthetic-text2sql]=data/text_to_code/synthetic-text2sql_enriched_metadata.jsonl
)
declare -A FIELD_GROUPS=(
  [apps]="what_it_does input_output query_variants tags"
  [synthetic-text2sql]="what_it_does query_variants database_elements operation_tags"
)
# name -> "retriever encoder_model"
RETRIEVERS=(
  "sparse|sparse|intfloat/e5-base-v2"
  "e5-base|dense|intfloat/e5-base-v2"
  "jina-0.5|dense|jinaai/jina-code-embeddings-0.5b"
  "bge-m3|dense|BAAI/bge-m3"
  "sfr-code-400m|dense|Salesforce/SFR-Embedding-Code-400M_R"
  "coderankembed|dense|nomic-ai/CodeRankEmbed"
)

mkdir -p logs/field_ablation
FAILED=()

for VARIANT in "${VARIANTS[@]}"; do
  case "$VARIANT" in
    only) PREFIX="field:" ;;
    code) PREFIX="field_code:" ;;
    *) echo "Unknown variant: $VARIANT (use only|code)"; exit 1 ;;
  esac

  for ENTRY in "${RETRIEVERS[@]}"; do
    IFS="|" read -r NAME RETRIEVER MODEL <<< "$ENTRY"
    if [ -n "${ONLY_RETRIEVERS:-}" ] && [[ " ${ONLY_RETRIEVERS} " != *" ${NAME} "* ]]; then
      continue
    fi
    for DATASET in apps synthetic-text2sql; do
      REPS=()
      for G in ${FIELD_GROUPS[$DATASET]}; do
        REPS+=("${PREFIX}${G}")
      done

      LOG="logs/field_ablation/${DATASET}_${NAME}_${VARIANT}.log"
      echo "[$(date '+%F %T')] ${DATASET} ${NAME} ${VARIANT}: ${REPS[*]} -> ${LOG}"

      # Start at BATCH_SIZE and halve on CUDA OOM (cached embeddings from
      # already-finished modes are reused, so a retry only redoes the rest).
      BS=${BATCH_SIZE:-32}
      while true; do
        echo "  batch_size=${BS}"
        if python retrieve.py \
          --dataset "$DATASET" \
          --metadata_path "${METADATA_PATHS[$DATASET]}" \
          --encoder_model "$MODEL" \
          --retriever "$RETRIEVER" \
          --representation "${REPS[@]}" \
          --no_per_query_timing \
          --batch_size "$BS" \
          --results_dir "retrieval_results/field_ablation/${DATASET}/${NAME}" \
          > "$LOG" 2>&1; then
          break
        fi
        if grep -q "OutOfMemoryError\|CUDA out of memory" "$LOG" && [ "$BS" -gt 1 ]; then
          BS=$((BS / 2))
          echo "  CUDA OOM -> retrying with batch_size=${BS}"
          continue
        fi
        echo "  FAILED (see ${LOG})"
        FAILED+=("${DATASET}_${NAME}_${VARIANT}")
        break
      done
    done
  done
done

echo "[$(date '+%F %T')] done. failed: ${FAILED[*]:-none}"
