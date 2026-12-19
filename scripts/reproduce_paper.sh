#!/usr/bin/env bash
# Tables, significance tests and figures from the saved runs (CPU, a few minutes).
#   bash scripts/reproduce_paper.sh   ->  analysis/results/*, analysis/figures/*
set -euo pipefail
cd "$(dirname "$0")/.."
python -m analysis.retrieval_significance        # Table 2 + Fig. 3 significance
python -m analysis.table3_reranker_inputs        # Table 3
python -m analysis.table4_code_only_reranking    # Table 4
python -m analysis.plot_fig2_stage_bars          # Fig. 2
python -m analysis.plot_fig3_heatmap             # Fig. 3
python -m analysis.annotation_cost               # annotation cost / efficiency
