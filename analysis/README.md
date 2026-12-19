# Analysis: significance tests, tables and figures

The scripts here read the saved runs (`retrieval_results/`, `RERANK/`), which
are not tracked: recreate them first with the commands in the main README.
Their outputs, as used for the paper, are included below so the numbers can be
checked without rerunning anything.

All tests are two-sided paired t-tests over queries (`scipy.stats.ttest_rel`),
pairing on query id, with Bonferroni correction within the family stated in
each table. Stars: `*` p < .05, `**` p < .01, `***` p < .001 (corrected).
Metrics: NDCG@3, NDCG@10, Recall@100, Recall@1000, recomputed per query with
`pytrec_eval`.

## Results included

### Retrieval

| Folder | Question | Produced by |
|---|---|---|
| `significance/ablation_heatmap/` | Every representation vs. code-only retrieval, all 6 retrievers, both datasets (`tables.md`, `ablation_table*.md`, CSVs). Source of the retrieval heatmaps. | `scripts/analyze_code_retrievers.sh` (runs `code_only_baseline_significance.py` + `make_ablation_table.py`) |
| `significance/proposed_method/` | Proposed retrieval (metadata + code) vs. every alternative, per retriever | `proposed_method_significance.py` |
| `field_ablation/` | Single metadata field alone and with code, 6 retrievers (`field_ablation_tables.md`, metrics and t-test CSVs) | `summarize_field_ablation.py` |

### Reranking (Qwen2.5-Coder-7B, top-100)

| Folder | Question | Produced by |
|---|---|---|
| `significance/rerank_inputs_coder7b/` | Reranker input: code + metadata (+ tags) vs. code only, metadata + code first stage, 5 retrievers | `coder7b_rerank_input_significance.py` |
| `significance/code_only_rerank_first_stage/` | Does a metadata-enriched first stage help a code-only reranker? (also a LaTeX table) | `code_only_rerank_first_stage_significance.py` |
| `significance/coderankembed_rerank_coder7b/` | The same comparisons for CodeRankEmbed | `coder7b_rerank_input_significance.py` |
| `significance/reranker_inputs/` | Pairwise comparisons among the three reranker inputs | `reranker_input_significance.py` |
| `significance/rerank_code_only/` | Code-only reranking by first-stage representation (CSV) | `rerank_code_only_significance.py` |
| `significance/reranking_vs_code_only/` | Reranking pipelines vs. code-only; source of the reranking heatmap | `code_only_baseline_significance.py` |
| `significance/proposed_method/reranking_significance.csv` | Proposed reranking (code + metadata + tags) vs. every alternative | `proposed_method_significance.py` |

### Baselines (doc2query, HyDE; e5-base-v2 and BM25)

`significance/STATISTICAL_REPORT.md` and the `significance/<dataset>_<retriever>*`
files compare doc2query and HyDE with code-only and metadata retrieval
(`run_significance_batch.py`, `significance_testing.py`).

## Figures included

| Folder | Figure | Script |
|---|---|---|
| `figures/retrieval_heatmaps/` | Retrieval heatmaps per dataset and metric (rows = representations, columns = retrievers) | `plot_paper_heatmaps.py`, `plot_compact_heatmaps.py` |
| `figures/merged_heatmap/` | APPS and Synthetic-Text2SQL in one heatmap per metric | `plot_merged_heatmap.py` |
| `figures/compact_dotplot/` | Dot-plot alternative to the heatmaps | `plot_compact_dotplot.py` |
| `figures/new_retrievers/` | Code vs. metadata + code for SFR-Code and CodeRankEmbed | `plot_new_retrievers_code_vs_metadata.py` |
| `figures/rerank_code_only_heatmaps/` | Code-only reranking by first stage | `plot_paper_heatmaps.py` |
| `bar_graph/stage_decomposition_pdfs_final_uniform_labels/`, `bar_graph/paper_figures_pdf/` | Stage-decomposition bars: retrieval vs. reranking gain per retriever | `bar_graph/bar_graph.ipynb` |

Figure labels: **Code** = code only, **Desc** = generated description,
**T** / **Tags** = tags; e.g. "Code+Desc" is the metadata + code
representation.

## Other scripts

| Script | Purpose |
|---|---|
| `estimate_metadata_generation_cost.py` | Token counts of the metadata-generation prompts and outputs (used for the cost numbers in RESULTS.md) |
| `plot_retrieval_ablation.py`, `plot_reranking_heatmap.py` | Alternative ablation / reranking figure layouts |
| `significance_wilcoxon.py` | Wilcoxon signed-rank variant of the tests (robustness check) |
| `learned_fusion_experiment.py` | Learned score fusion vs. RRF (exploratory) |
| `plot_umap.py` | UMAP of the embedding spaces (exploratory) |

Outputs of the exploratory scripts are not included.
