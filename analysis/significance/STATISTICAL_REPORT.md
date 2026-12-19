# Statistical Significance Report — RQ3 Retrieval Augmentation

Scope: `apps` and `synthetic-text2sql`, covering retrieval (new augmentation
modes + the pre-existing metadata-augmentation baselines) and reranking.
Dense encoder throughout: `intfloat/e5-base-v2`.

---

## 1. Method (for the paper's Methods / Evaluation section)

For each comparison, we recomputed **per-query** NDCG@10 and NDCG@1 directly
from the saved ranked/reranked result lists using `pytrec_eval`, matching the
scoring used for the aggregate metrics reported elsewhere. We then ran a
**paired-samples t-test** (`scipy.stats.ttest_rel`) between the baseline
condition and each comparison condition, pairing on query ID so the test
isolates the effect of the retrieval/reranking method rather than
query-to-query difficulty variance. Because multiple comparisons were run
against a single baseline within each (retriever, dataset) setting, we applied
a **Bonferroni correction**, scaling each raw p-value by the number of
comparisons tested together in that family (metric × mode combinations).
Effects were considered significant at the Bonferroni-corrected threshold
α = .05. All test statistics are reported as *t*(*df*), where *df* = *N* − 1
and *N* is the number of paired queries (apps: *N* = 3765; synthetic-text2sql:
*N* = 5851).

Retrieval baselines were `code_only` for dense/sparse/rrf-dense⊕sparse
retrievers and `rrf_metadata_code` for the pure metadata⊕code RRF retriever
(which has no `code_only`-only mode). Reranking baseline was
`metadata_plus_code`, per the evaluation protocol used for this project.

---

## 2. Retrieval — new augmentation modes vs. baseline

### 2.1 apps (*N* = 3765, *df* = 3764)

| Retriever | Comparison | Mean Δ NDCG@10 | *t* | *p* (raw) | *p* (Bonferroni) | Sig. |
|---|---|---:|---:|---:|---:|:-:|
| dense | metadata_only_no_queries | −0.004 | −0.91 | .361 | 1.000 | |
| dense | doc2query_only | +0.014 | 2.87 | .004 | .033 | \* |
| dense | doc2query_plus_code | +0.039 | 8.40 | <.001 | <.001 | \*\* |
| dense | hyde | +0.056 | 10.88 | <.001 | <.001 | \*\* |
| sparse (BM25) | doc2query_plus_code | +0.108 | 24.48 | <.001 | <.001 | \*\* |
| sparse (BM25) | hyde (BM25 pseudo-query) | +0.055 | 16.00 | <.001 | <.001 | \*\* |
| rrf (metadata⊕code fusion)† | doc2query_code | −0.012 | −3.43 | <.001 | .001 | \*\* |
| rrf, dense⊕sparse | doc2query_plus_code | +0.104 | 21.88 | <.001 | <.001 | \*\* |
| rrf, dense⊕sparse | hyde | +0.055 | 11.81 | <.001 | <.001 | \*\* |

† baseline is `rrf_metadata_code`, not `code_only`, for this row.

### 2.2 synthetic-text2sql (*N* = 5851, *df* = 5850)

| Retriever | Comparison | Mean Δ NDCG@10 | *t* | *p* (raw) | *p* (Bonferroni) | Sig. |
|---|---|---:|---:|---:|---:|:-:|
| dense | metadata_only_no_queries | −0.043 | −21.08 | <.001 | <.001 | \*\* |
| dense | doc2query_only | +0.120 | 29.90 | <.001 | <.001 | \*\* |
| dense | doc2query_plus_code | +0.142 | 37.82 | <.001 | <.001 | \*\* |
| dense | hyde | +0.025 | 7.32 | <.001 | <.001 | \*\* |
| sparse (BM25) | doc2query_plus_code | +0.471 | 98.66 | <.001 | <.001 | \*\* |
| sparse (BM25) | hyde (BM25 pseudo-query) | +0.095 | 22.08 | <.001 | <.001 | \*\* |
| rrf (metadata⊕code fusion)† | doc2query_code | −0.079 | −20.35 | <.001 | <.001 | \*\* |
| rrf, dense⊕sparse | doc2query_plus_code | +0.145 | 28.09 | <.001 | <.001 | \*\* |
| rrf, dense⊕sparse | hyde | +0.002 | 0.27 | .787 | 1.000 | |

† baseline is `rrf_metadata_code`, not `code_only`, for this row.

*NDCG@1 results, raw means, and per-comparison family sizes are in the
companion CSVs (`analysis/significance/{apps,synthetic-text2sql}_{dense,sparse,rrf,rrf_dense_sparse}_significance.csv`); omitted here for length but every NDCG@1 test is significant in the same direction as NDCG@10 except `apps/dense/doc2query_only`, `apps/dense/metadata_only_no_queries`, and `synthetic-text2sql/rrf_dense_sparse/doc2query_plus_code` and `.../hyde`, which are not significant on NDCG@1.*

---

## 3. Retrieval — metadata-augmentation baselines vs. code_only

(Pre-existing modes from before this round of work, dense retriever, e5-base-v2. Included for completeness since these are the field/tag-augmentation results the new modes are compared against conceptually.)

### 3.1 apps (*N* = 3765, *df* = 3764)

| Comparison | Mean Δ NDCG@10 | *t* | *p* (raw) | *p* (Bonferroni) | Sig. |
|---|---:|---:|---:|---:|:-:|
| metadata_only | +0.082 | 15.50 | <.001 | <.001 | \*\* |
| metadata_only_with_tags | +0.079 | 14.90 | <.001 | <.001 | \*\* |
| metadata_plus_code | +0.073 | 14.92 | <.001 | <.001 | \*\* |
| metadata_plus_code_with_tags | +0.065 | 13.23 | <.001 | <.001 | \*\* |

### 3.2 synthetic-text2sql (*N* = 5851, *df* = 5850)

| Comparison | Mean Δ NDCG@10 | *t* | *p* (raw) | *p* (Bonferroni) | Sig. |
|---|---:|---:|---:|---:|:-:|
| metadata_only | +0.147 | 38.08 | <.001 | <.001 | \*\* |
| metadata_only_with_tags | +0.146 | 38.09 | <.001 | <.001 | \*\* |
| metadata_plus_code | +0.152 | 41.49 | <.001 | <.001 | \*\* |
| metadata_plus_code_with_tags | +0.145 | 39.37 | <.001 | <.001 | \*\* |

---

## 4. Reranking — modes vs. metadata_plus_code baseline

### 4.1 apps (*N* = 3765, *df* = 3764)

| Comparison | Mean Δ NDCG@10 | *t* | *p* (raw) | *p* (Bonferroni) | Sig. |
|---|---:|---:|---:|---:|:-:|
| code_only | −0.102 | −12.98 | <.001 | <.001 | \*\* |
| metadata_only | −0.394 | −52.12 | <.001 | <.001 | \*\* |
| metadata_plus_code_with_tags | +0.017 | 8.22 | <.001 | <.001 | \*\* |

### 4.2 synthetic-text2sql (*N* = 5851, *df* = 5850)

| Comparison | Mean Δ NDCG@10 | *t* | *p* (raw) | *p* (Bonferroni) | Sig. |
|---|---:|---:|---:|---:|:-:|
| code_only | −0.010 | −3.73 | <.001 | .001 | \*\* |
| metadata_only | −0.659 | −230.42 | <.001 | <.001 | \*\* |
| metadata_plus_code_with_tags | +0.089 | 28.42 | <.001 | <.001 | \*\* |

*NDCG@1: identical significance pattern except `synthetic-text2sql/code_only`, which is not significant on NDCG@1 (Δ = −0.012, p_bonf = .411).*

---

## 5. Summary sentences (draftable)

- *"doc2query_plus_code produced a significant NDCG@10 improvement over the
  code_only baseline in every retrieval setting tested except pure
  metadata⊕code RRF fusion, on both apps (Δ range +0.039 to +0.108,
  all p < .001 after Bonferroni correction) and synthetic-text2sql (Δ range
  +0.142 to +0.471, all p < .001)."*
- *"HyDE similarly produced significant gains across most retrievers
  (p < .001), with the exception of RRF dense⊕sparse fusion on
  synthetic-text2sql, where the effect was negligible and not significant
  (Δ = 0.002, t(5850) = 0.27, p = .787 uncorrected)."*
- *"Reranking on metadata_only first-stage input produced a severe and highly
  significant NDCG@10 regression relative to metadata_plus_code on both
  datasets (apps: Δ = −0.394, t(3764) = −52.12; synthetic-text2sql:
  Δ = −0.659, t(5850) = −230.42; both p < .001), a substantially larger
  effect than the corresponding retrieval-stage comparison."*
- *"Adding tag information to metadata_plus_code produced a small but highly
  significant NDCG@10 gain at the reranking stage on both datasets
  (p < .001), the only augmentation tested that was significantly positive
  in every setting evaluated."*

---

## Source data

- Retrieval, new modes: `analysis/significance/{apps,synthetic-text2sql}_{dense,sparse,rrf,rrf_dense_sparse}_significance.csv`
- Retrieval, metadata baselines: `analysis/significance/old_runs/apps_e5-base_significance.csv`, `analysis/significance/old_runs/synthetic-text2sql_dense_significance.csv` (full 31-group, 5-dataset historical batch also available in `analysis/significance/old_runs/`)
- Reranking: `analysis/significance/reranking/{apps,synthetic-text2sql}_significance.csv`
- Test implementation: `analysis/significance_testing.py`
