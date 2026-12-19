#!/bin/bash
# Coder-model pointwise reranking (qwen-2.5-coder-7b-instruct, same setup as
# the existing RERANK/ runs: metadata+code first stage, top-100 in/out, 8192
# input tokens) for the two added code retrievers, SFR-Embedding-Code-400M_R
# and CodeRankEmbed, on apps and synthetic-text2sql (12 runs). Uses LLM_BATCH
# (default 250) concurrent calls; scores do not depend on it.
#
# Output follows the existing coder layout:
#   code_metadata_tags / code_metadata -> RERANK/<ds>/retriever_metadata_code/<retriever>/<mode>/
#   code_only                          -> RERANK/apps/code_prompt/<retriever>/metadata_code/
#                                         RERANK/text2sql/prompt_code/<retriever>/metadata_code/
#
# Waits for scripts/run_general_llm_reranking_code_retrievers.sh to finish
# (one reranking run at a time on the gateway) and for each first-stage file.
set -uo pipefail
cd "$(dirname "$0")/.."

LLM_MODEL="${LLM_MODEL:-qwen-2.5-coder-7b-instruct}"
TOKENIZER_NAME="${TOKENIZER_NAME:-Qwen/Qwen2.5-Coder-7B-Instruct}"
LLM_BATCH="${LLM_BATCH:-250}"
MODES=(code_metadata_tags code_metadata code_only)

declare -A METADATA_PATHS=(
  [apps]=data/text_to_code/apps_w_io/apps_enriched_metadata.jsonl
  [synthetic-text2sql]=data/text_to_code/synthetic-text2sql_enriched_metadata.jsonl
)
declare -A RERANK_DIR=([apps]=apps [synthetic-text2sql]=text2sql)
declare -A CODE_PROMPT_DIR=([apps]=code_prompt [synthetic-text2sql]=prompt_code)
# retriever|results folder name|encoder file suffix
RETRIEVERS=(
  "sfr_code|sfr-code-400m|Salesforce__SFR-Embedding-Code-400M_R"
  "coderankembed|coderankembed|nomic-ai__CodeRankEmbed"
)

LOG_DIR="logs/coder_reranking/${LLM_MODEL}"
mkdir -p "$LOG_DIR"

while ps -eo args | grep -qx "/bin/bash scripts/run_general_llm_reranking\.sh" \
   || ps -eo args | grep -qx "/bin/bash scripts/run_general_llm_reranking_code_retrievers\.sh"; do
  sleep 300
done
echo "[$(date '+%F %T')] Llama reranking finished; starting coder reranking for SFR / CodeRankEmbed"

for MODE in "${MODES[@]}"; do
  for DATASET in apps synthetic-text2sql; do
    for ENTRY in "${RETRIEVERS[@]}"; do
      IFS="|" read -r RET FOLDER SUFFIX <<< "$ENTRY"
      FIRST="retrieval_results/${DATASET}/${FOLDER}/${DATASET}_metadata_plus_code_${SUFFIX}_ranked_results.json"
      if [ "$MODE" = code_only ]; then
        OUT="RERANK/${RERANK_DIR[$DATASET]}/${CODE_PROMPT_DIR[$DATASET]}/${RET}/metadata_code"
      else
        OUT="RERANK/${RERANK_DIR[$DATASET]}/retriever_metadata_code/${RET}/${MODE}"
      fi
      LOG="${LOG_DIR}/${DATASET}_${RET}_${MODE}.log"
      if ls "$OUT"/*_metrics.json >/dev/null 2>&1; then
        echo "[$(date '+%F %T')] skip (done) ${DATASET} ${RET} ${MODE}"
        continue
      fi
      until [ -f "$FIRST" ]; do
        echo "[$(date '+%F %T')] waiting for first-stage results: ${FIRST}"
        sleep 1800
      done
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
echo "[$(date '+%F %T')] all done"
