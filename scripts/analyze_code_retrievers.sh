#!/bin/bash
# Significance tests, tables and heatmaps (NDCG@10, Recall@100, Recall@1000)
# for all 6 first-stage retrievers on apps and synthetic-text2sql. Needs the
# coir-eval package (qrels). Run after scripts/run_code_retrievers.sh; safe to
# re-run on its own.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=.

SIG=analysis/significance/ablation_heatmap
python analysis/code_only_baseline_significance.py \
  --datasets apps synthetic-text2sql --output_dir "$SIG"
python analysis/make_ablation_table.py --csv "$SIG/retrieval_significance.csv" --out "$SIG/ablation_table.md"
python analysis/summarize_field_ablation.py
python analysis/plot_paper_heatmaps.py --retrieval_csv "$SIG/retrieval_significance.csv"

echo "tables:   $SIG/ablation_table.md, analysis/field_ablation/field_ablation_tables.md"
echo "heatmaps: analysis/figures/retrieval_heatmaps/retrieval_{apps,text2sql}_{ndcg_cut_10,recall_100,recall_1000}.{png,pdf}"
