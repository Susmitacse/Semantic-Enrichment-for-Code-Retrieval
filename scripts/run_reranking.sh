#!/usr/bin/env bash
# LLM pointwise reranking of the top-100 first-stage results.
# Needs the first-stage runs from scripts/run_retrieval.sh. The reranker runs
# locally with Hugging Face transformers (LLM_BACKEND=hf, default) or on an
# OpenAI-compatible server such as vLLM (LLM_BACKEND=vllm, see README).
#
#   LLM_MODEL=<hf-model-id> bash scripts/run_reranking.sh
#   LLM_MODEL=<hf-model-id> DATASETS="apps" RETRIEVERS="jina-code" bash scripts/run_reranking.sh
#
# Writes runs/reranking/<dataset>/<retriever>/<first_stage>/<dataset>_<mode>_..._{reranked_results,metrics}.json
#   first_stage = code | metadata_code | metadata_tags_code (where the top-100 came from)
#   mode        = code_only | code_metadata | code_metadata_tags (what the reranker sees)
set -euo pipefail
cd "$(dirname "$0")/.."

DATASETS=${DATASETS:-"apps synthetic-text2sql"}
RETRIEVERS=${RETRIEVERS:-"e5-base bge-m3 jina-code coderankembed bm25"}
RUNS_DIR=${RUNS_DIR:-runs}
LLM_BACKEND=${LLM_BACKEND:-hf}                              # hf | vllm
LLM_MODEL=${LLM_MODEL:?set LLM_MODEL to a Hugging Face model id (or the name the server serves)}
TOKENIZER=${TOKENIZER:-$LLM_MODEL}                          # used for the 8192-token budget
LLM_BASE_URL=${LLM_BASE_URL:-http://localhost:8000/v1}      # vllm only
# BATCH: parallel requests (vllm) or prompts per forward pass (hf)
if [ "$LLM_BACKEND" = vllm ]; then BATCH=${BATCH:-100}; else BATCH=${BATCH:-8}; fi

# first stage -> retrieval mode it reads, and the reranker inputs run on it
declare -A FS_MODE=([code]=code_only [metadata_code]=metadata_plus_code [metadata_tags_code]=metadata_plus_code_with_tags)
declare -A FS_RERANK=(
  [metadata_code]="code_only code_metadata code_metadata_tags"   # what the reranker sees
  [code]="code_only"                                            # code-only pipeline
  [metadata_tags_code]="code_only"                              # code reranker on a richer first stage
)

for ds in $DATASETS; do
  meta=data/${ds}_enriched_metadata.jsonl
  for r in $RETRIEVERS; do
    for fs in metadata_code code metadata_tags_code; do
      first=$(ls "$RUNS_DIR/retrieval/$ds/$r/${ds}_${FS_MODE[$fs]}_"*__*_ranked_results.json 2>/dev/null \
              | grep -v "_${FS_MODE[$fs]}_with_tags_" | head -1 || true)
      [ -n "$first" ] || { echo "Missing first stage $ds/$r/${FS_MODE[$fs]}: run scripts/run_retrieval.sh"; exit 1; }
      echo "=== $ds / $r / first stage $fs: ${FS_RERANK[$fs]} ==="
      python rerank.py --dataset "$ds" --metadata_path "$meta" --first_stage_results "$first" \
        --mode ${FS_RERANK[$fs]} \
        --llm_backend "$LLM_BACKEND" --llm_model "$LLM_MODEL" --tokenizer_name "$TOKENIZER" \
        --base_url "$LLM_BASE_URL" \
        --top_k_in 100 --top_k_out 100 --max_input_tokens 8192 --batch_size "$BATCH" \
        --results_dir "$RUNS_DIR/reranking/$ds/$r/$fs"
    done
  done
done
