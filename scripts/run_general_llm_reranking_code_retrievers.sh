#!/bin/bash
# Same general-LLM pointwise reranking as scripts/run_general_llm_reranking.sh
# (llama-3-8b-instruct, metadata+code first stage, top-100 in/out, 8192 input
# tokens, 250 concurrent calls; inputs code_metadata_tags, code_metadata,
# code_only) for the two added code retrievers, SFR-Embedding-Code-400M_R and
# CodeRankEmbed, on apps and synthetic-text2sql (12 runs).
#
# Waits for scripts/run_general_llm_reranking.sh to finish (one run at a time
# on the gateway), and for each first-stage file to exist (produced on the GPU
# pod by scripts/run_code_retrievers.sh).
# Results: RERANK/<apps|text2sql>/general_llm/<LLM_MODEL>/<retriever>/<mode>/
set -uo pipefail
cd "$(dirname "$0")/.."

LLM_MODEL="${LLM_MODEL:-llama-3-8b-instruct}"
TOKENIZER_NAME="${TOKENIZER_NAME:-meta-llama/Meta-Llama-3-8B-Instruct}"
LLM_BATCH="${LLM_BATCH:-250}"
MODES=(code_metadata_tags code_metadata code_only)

declare -A METADATA_PATHS=(
  [apps]=data/text_to_code/apps_w_io/apps_enriched_metadata.jsonl
  [synthetic-text2sql]=data/text_to_code/synthetic-text2sql_enriched_metadata.jsonl
)
declare -A RERANK_DIR=([apps]=apps [synthetic-text2sql]=text2sql)
# retriever|results folder name|encoder file suffix
RETRIEVERS=(
  "sfr-code-400m|sfr-code-400m|Salesforce__SFR-Embedding-Code-400M_R"
  "coderankembed|coderankembed|nomic-ai__CodeRankEmbed"
)

LOG_DIR="logs/general_llm_reranking/${LLM_MODEL}"
mkdir -p "$LOG_DIR"

# One reranking run at a time on the gateway: wait for the main driver.
while ps -eo args | grep -qx "/bin/bash scripts/run_general_llm_reranking\.sh"; do sleep 300; done
echo "[$(date '+%F %T')] main reranking driver finished; starting SFR / CodeRankEmbed"

for MODE in "${MODES[@]}"; do
  for DATASET in apps synthetic-text2sql; do
    for ENTRY in "${RETRIEVERS[@]}"; do
      IFS="|" read -r RET FOLDER SUFFIX <<< "$ENTRY"
      FIRST="retrieval_results/${DATASET}/${FOLDER}/${DATASET}_metadata_plus_code_${SUFFIX}_ranked_results.json"
      OUT="RERANK/${RERANK_DIR[$DATASET]}/general_llm/${LLM_MODEL}/${RET}/${MODE}"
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
