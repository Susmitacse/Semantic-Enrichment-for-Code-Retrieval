#!/bin/bash
# Pointwise LLM reranking of the metadata+code first-stage results with a
# general (non-code) LLM, mirroring the qwen-2.5-coder-7b-instruct runs in
# RERANK/ (same reranker, top-100 in/out, batch 100, 8192 input tokens):
#   reranker inputs: code_metadata_tags (proposed), code_metadata, code_only
#   retrievers:      e5-base, bge-m3, jina-code-0.5b, bm25
#   datasets:        apps, synthetic-text2sql
# One run at a time, LLM_BATCH (default 250) calls in flight: prompts are
# batched across queries. The gateway caps each account at 256 in-flight
# requests (HTTP 429 above that), so 250 is the practical maximum.
# Results: RERANK/<apps|text2sql>/general_llm/<LLM_MODEL>/<retriever>/<mode>/
# Env: IDA_LLM_API_KEY. Override LLM_MODEL / TOKENIZER_NAME to use another LLM.
#
# Usage: scripts/run_general_llm_reranking.sh
set -uo pipefail
cd "$(dirname "$0")/.."

LLM_MODEL="${LLM_MODEL:-llama-3-8b-instruct}"
TOKENIZER_NAME="${TOKENIZER_NAME:-meta-llama/Meta-Llama-3-8B-Instruct}"
MODES=(code_metadata_tags code_metadata code_only)
LLM_BATCH="${LLM_BATCH:-250}"

declare -A METADATA_PATHS=(
  [apps]=data/text_to_code/apps_w_io/apps_enriched_metadata.jsonl
  [synthetic-text2sql]=data/text_to_code/synthetic-text2sql_enriched_metadata.jsonl
)
declare -A RERANK_DIR=([apps]=apps [synthetic-text2sql]=text2sql)
# dataset -> "retriever|metadata+code first-stage ranked results" ...
FIRST_STAGE_apps=(
  "e5-base|retrieval_results/apps/e5-base/apps_metadata_plus_code_intfloat__e5-base-v2_ranked_results.json"
  "bge-m3|retrieval_results/apps/bge-m3/apps_metadata_plus_code_BAAI__bge-m3_ranked_results.json"
  "jina-code|retrieval_results/apps/jina-0.5/apps_metadata_plus_code_jinaai__jina-code-embeddings-0.5b_ranked_results.json"
  "bm25|retrieval_results/apps/sparse/apps_metadata_plus_code_intfloat__e5-base-v2_ranked_results.json"
)
FIRST_STAGE_text2sql=(
  "e5-base|retrieval_results/synthetic-text2sql/dense/synthetic-text2sql_metadata_plus_code_intfloat__e5-base-v2_ranked_results.json"
  "bge-m3|retrieval_results/synthetic-text2sql/dense_bge_m3/synthetic-text2sql_metadata_plus_code_BAAI__bge-m3_ranked_results.json"
  "jina-code|retrieval_results/synthetic-text2sql/jina-0.5/synthetic-text2sql_metadata_plus_code_jinaai__jina-code-embeddings-0.5b_ranked_results.json"
  "bm25|retrieval_results/synthetic-text2sql/sparse/synthetic-text2sql_metadata_plus_code_intfloat__e5-base-v2_ranked_results.json"
)

LOG_DIR="logs/general_llm_reranking/${LLM_MODEL}"
mkdir -p "$LOG_DIR"

run_all() {
  for MODE in "${MODES[@]}"; do
    for DATASET in apps synthetic-text2sql; do
      local -n ENTRIES="FIRST_STAGE_${RERANK_DIR[$DATASET]}"
      for ENTRY in "${ENTRIES[@]}"; do
        IFS="|" read -r RET FIRST <<< "$ENTRY"
        local OUT="RERANK/${RERANK_DIR[$DATASET]}/general_llm/${LLM_MODEL}/${RET}/${MODE}"
        local LOG="${LOG_DIR}/${DATASET}_${RET}_${MODE}.log"
        if ls "$OUT"/*_metrics.json >/dev/null 2>&1; then
          echo "[$(date '+%F %T')] skip (done) ${DATASET} ${RET} ${MODE}"
          continue
        fi
        echo "[$(date '+%F %T')] ${DATASET} ${RET} ${MODE} -> ${OUT}"
        if ! python rerank.py \
          --dataset "$DATASET" \
          --metadata_path "${METADATA_PATHS[$DATASET]}" \
          --first_stage_results "$FIRST" \
          --mode "$MODE" \
          --llm_backend ida \
          --llm_model "$LLM_MODEL" \
          --tokenizer_name "$TOKENIZER_NAME" \
          --top_k_in 100 --top_k_out 100 --batch_size "$LLM_BATCH" \
          --max_input_tokens 8192 \
          --results_dir "$OUT" \
          > "$LOG" 2>&1; then
          echo "[$(date '+%F %T')]   FAILED ${DATASET} ${RET} ${MODE} (see ${LOG})"
        fi
      done
    done
  done
}

run_all
echo "[$(date '+%F %T')] all done"
