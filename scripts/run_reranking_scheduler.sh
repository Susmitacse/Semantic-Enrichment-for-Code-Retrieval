#!/bin/bash
# Priority scheduler for all remaining pointwise reranking runs, one at a time,
# at the gateway's per-account limit (LLM_BATCH=256 in-flight calls).
#
# Job grid: see JOBS below. A run whose first-stage file (from the GPU pod) is
# not there yet is skipped and retried later, so the gateway never waits on it.
# Runs that already have metrics are skipped. Before each run it waits for the
# gateway to have the model up. WAIT_PID: a running rerank.py to wait for first.
#
# Output: coder 7B  -> existing coder layout (retriever_metadata_code/ and
#                      code_prompt|prompt_code/<retriever>/metadata_code/)
#         coder 14B -> RERANK/<ds>/coder_14b/<retriever>/<mode>/
#         llama     -> RERANK/<ds>/general_llm/llama-3-8b-instruct/<retriever>/<mode>/
set -uo pipefail
cd "$(dirname "$0")/.."
LLM_BATCH="${LLM_BATCH:-250}"

declare -A METADATA_PATHS=(
  [apps]=data/text_to_code/apps_w_io/apps_enriched_metadata.jsonl
  [synthetic-text2sql]=data/text_to_code/synthetic-text2sql_enriched_metadata.jsonl
)
declare -A DS_DIR=([apps]=apps [synthetic-text2sql]=text2sql)
declare -A CODE_PROMPT_DIR=([apps]=code_prompt [synthetic-text2sql]=prompt_code)
declare -A TOKENIZER=(
  [llama-3-8b-instruct]=meta-llama/Meta-Llama-3-8B-Instruct
  [qwen-2.5-coder-7b-instruct]=Qwen/Qwen2.5-Coder-7B-Instruct
  [qwen-2.5-coder-14b-instruct]=Qwen/Qwen2.5-Coder-14B-Instruct
)

first_stage() {  # dataset retriever [fs] -> first-stage ranked results path
  # fs: code | metadata_code (default) | metadata_tags_code
  local FS="${3:-metadata_code}"
  if [ "$FS" != metadata_code ]; then
    local REP=code_only; [ "$FS" = metadata_tags_code ] && REP=metadata_plus_code_with_tags
    case "$2" in
      coderankembed) echo "retrieval_results/$1/coderankembed/$1_${REP}_nomic-ai__CodeRankEmbed_ranked_results.json" ;;
    esac
    return
  fi
  case "$1/$2" in
    apps/e5-base) echo retrieval_results/apps/e5-base/apps_metadata_plus_code_intfloat__e5-base-v2_ranked_results.json ;;
    apps/bge-m3) echo retrieval_results/apps/bge-m3/apps_metadata_plus_code_BAAI__bge-m3_ranked_results.json ;;
    apps/jina-code) echo retrieval_results/apps/jina-0.5/apps_metadata_plus_code_jinaai__jina-code-embeddings-0.5b_ranked_results.json ;;
    apps/bm25) echo retrieval_results/apps/sparse/apps_metadata_plus_code_intfloat__e5-base-v2_ranked_results.json ;;
    synthetic-text2sql/e5-base) echo retrieval_results/synthetic-text2sql/dense/synthetic-text2sql_metadata_plus_code_intfloat__e5-base-v2_ranked_results.json ;;
    synthetic-text2sql/bge-m3) echo retrieval_results/synthetic-text2sql/dense_bge_m3/synthetic-text2sql_metadata_plus_code_BAAI__bge-m3_ranked_results.json ;;
    synthetic-text2sql/jina-code) echo retrieval_results/synthetic-text2sql/jina-0.5/synthetic-text2sql_metadata_plus_code_jinaai__jina-code-embeddings-0.5b_ranked_results.json ;;
    synthetic-text2sql/bm25) echo retrieval_results/synthetic-text2sql/sparse/synthetic-text2sql_metadata_plus_code_intfloat__e5-base-v2_ranked_results.json ;;
    */sfr-code-400m) echo "retrieval_results/$1/sfr-code-400m/$1_metadata_plus_code_Salesforce__SFR-Embedding-Code-400M_R_ranked_results.json" ;;
    */coderankembed) echo "retrieval_results/$1/coderankembed/$1_metadata_plus_code_nomic-ai__CodeRankEmbed_ranked_results.json" ;;
  esac
}

out_dir() {  # llm dataset retriever mode [fs]
  local LLM="$1" DS="$2" RET="$3" MODE="$4" FS="${5:-metadata_code}"
  if [ "$LLM" = llama-3-8b-instruct ]; then
    echo "RERANK/${DS_DIR[$DS]}/general_llm/${LLM}/${RET}/${MODE}"
  elif [ "$LLM" = qwen-2.5-coder-14b-instruct ]; then
    echo "RERANK/${DS_DIR[$DS]}/coder_14b/${RET}/${MODE}"
  else
    local R="$RET"; [ "$RET" = sfr-code-400m ] && R=sfr_code
    if [ "$MODE" = code_only ]; then
      echo "RERANK/${DS_DIR[$DS]}/${CODE_PROMPT_DIR[$DS]}/${R}/${FS}"
    else
      echo "RERANK/${DS_DIR[$DS]}/retriever_metadata_code/${R}/${MODE}"
    fi
  fi
}

wait_for_model() {  # llm: block until the gateway answers for this model
  # Idle models are shut down by the gateway and can take a long time to come
  # back ("... is starting up" 503s), longer than rerank.py's per-call retries.
  local LLM="$1" CODE
  while true; do
    CODE=$(python - "$LLM" <<'PY2'
import os, sys, httpx
try:
    r = httpx.post("http://api.llm.apps.os.dcs.gla.ac.uk/v1/completions",
                   headers={"Authorization": "Bearer " + os.environ["IDA_LLM_API_KEY"]},
                   json={"model": sys.argv[1], "prompt": "Say OK", "max_tokens": 1},
                   timeout=httpx.Timeout(120, connect=10))
    print(r.status_code)
except Exception:
    print("ERR")
PY2
)
    [ "$CODE" = 200 ] && return 0
    echo "[$(date '+%F %T')] ${LLM} not ready (${CODE}); retrying in 60s"
    sleep 60
  done
}

# Job list in priority order: "llm|dataset|retriever|mode[|first-stage rep]"
# Current grid: Qwen2.5-Coder-14B on the two code retrievers (Jina-Code,
# CodeRankEmbed), inputs code_metadata_tags (proposed) then code_only.
# (Earlier grids: Qwen2.5-Coder-7B on CodeRankEmbed -- done; Llama-3-8B --
# stopped: it answered "yes" to ~92% of candidates with the raw prompt.)
JOBS=()
# Does first-stage metadata help a code-only reranker indirectly? Coder-7B
# code-only reranking of CodeRankEmbed's code and metadata+tags+code first
# stages (metadata+code is already done).
for DS in apps synthetic-text2sql; do
  for FS in code metadata_tags_code; do
    JOBS+=("qwen-2.5-coder-7b-instruct|$DS|coderankembed|code_only|$FS")
  done
done
# (Qwen2.5-Coder-14B runs removed at the user's request: 7B only.)

if [ -n "${WAIT_PID:-}" ]; then
  while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 60; done
  echo "[$(date '+%F %T')] rerank.py pid ${WAIT_PID} finished"
fi
echo "[$(date '+%F %T')] scheduler start: ${#JOBS[@]} jobs, LLM_BATCH=${LLM_BATCH}"

declare -A FAILED=()
declare -A TRIES=()
while true; do
  RAN=0; PENDING=0
  for JOB in "${JOBS[@]}"; do
    IFS="|" read -r LLM DS RET MODE FS <<< "$JOB"
    FS="${FS:-metadata_code}"
    OUT=$(out_dir "$LLM" "$DS" "$RET" "$MODE" "$FS")
    ls "$OUT"/*_metrics.json >/dev/null 2>&1 && continue
    [ -n "${FAILED[$JOB]:-}" ] && continue
    FIRST=$(first_stage "$DS" "$RET" "$FS")
    if [ ! -f "$FIRST" ]; then PENDING=$((PENDING + 1)); continue; fi
    LOG_DIR="logs/reranking_scheduler/${LLM}"; mkdir -p "$LOG_DIR"
    LOG="${LOG_DIR}/${DS}_${RET}_${MODE}.log"
    [ "$FS" != metadata_code ] && LOG="${LOG_DIR}/${DS}_${RET}_${MODE}_fs-${FS}.log"
    wait_for_model "$LLM"
    echo "[$(date '+%F %T')] ${LLM} ${DS} ${RET} ${MODE} -> ${OUT}"
    if ! python rerank.py \
      --dataset "$DS" --metadata_path "${METADATA_PATHS[$DS]}" \
      --first_stage_results "$FIRST" --mode "$MODE" \
      --llm_backend ida --llm_model "$LLM" --tokenizer_name "${TOKENIZER[$LLM]}" \
      --top_k_in 100 --top_k_out 100 --batch_size "$LLM_BATCH" --max_input_tokens 8192 \
      --results_dir "$OUT" > "$LOG" 2>&1; then
      # One more attempt later (e.g. gateway trouble); give up after 2 failures.
      TRIES[$JOB]=$(( ${TRIES[$JOB]:-0} + 1 ))
      cp "$LOG" "${LOG%.log}_failed${TRIES[$JOB]}.log"
      echo "[$(date '+%F %T')]   FAILED attempt ${TRIES[$JOB]} (see ${LOG%.log}_failed${TRIES[$JOB]}.log)"
      [ "${TRIES[$JOB]}" -ge 2 ] && FAILED[$JOB]=1
    fi
    RAN=1
    break  # re-scan from the top: highest-priority runnable job next
  done
  if [ "$RAN" = 0 ]; then
    if [ "$PENDING" = 0 ]; then break; fi
    echo "[$(date '+%F %T')] ${PENDING} job(s) waiting for first-stage results; checking again in 30 min"
    sleep 1800
  fi
done
echo "[$(date '+%F %T')] all done. failed: ${!FAILED[*]}"
