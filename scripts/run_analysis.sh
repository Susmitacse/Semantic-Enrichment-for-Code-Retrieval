#!/usr/bin/env bash
# Paired significance tests and cost statistics from the saved runs (CPU, a few minutes).
#   bash scripts/run_analysis.sh   ->  runs/analysis/*
set -euo pipefail
cd "$(dirname "$0")/.."
python -m analysis.retrieval_significance          # first stage: Code vs. every representation
python -m analysis.reranker_input_significance     # reranker input: Code vs. Code|Desc vs. Code|Desc|Tags
python -m analysis.first_stage_for_code_reranker   # code-only reranker on different first stages
python -m analysis.annotation_cost --tokenizer "${ANNOTATION_TOKENIZER:?set ANNOTATION_TOKENIZER to the annotation model}"  # annotation cost / efficiency
