# Code only vs. Metadata + Code: SFR-Code-400M and CodeRank

Source: analysis/significance/ablation_heatmap/retrieval_significance.csv.
Stars on the Metadata + Code rows: paired t-test vs. the same retriever's Code only run,
Bonferroni-corrected over 42 comparisons per (dataset, retriever).
\* p<.05, \*\* p<.01, \*\*\* p<.001; no star = not significant. Δ = Metadata + Code − Code only.

## APPS (N = 3,765 queries)

| Retriever | Method | NDCG@10 | Recall@100 | Recall@1000 |
|---|---|---:|---:|---:|
| SFR-Code-400M | Code only | 0.4957 | 0.8611 | 0.9782 |
| SFR-Code-400M | Metadata + Code | 0.5869\*\*\* (+0.0912) | 0.9046\*\*\* (+0.0436) | 0.9838 (+0.0056) |
| CodeRank | Code only | 0.2344 | 0.5668 | 0.8364 |
| CodeRank | Metadata + Code | 0.3213\*\*\* (+0.0869) | 0.6704\*\*\* (+0.1036) | 0.9052\*\*\* (+0.0688) |

## Synthetic-Text2SQL (N = 5,851 queries)

| Retriever | Method | NDCG@10 | Recall@100 | Recall@1000 |
|---|---|---:|---:|---:|
| SFR-Code-400M | Code only | 0.6425 | 0.9940 | 0.9997 |
| SFR-Code-400M | Metadata + Code | 0.7283\*\*\* (+0.0858) | 0.9911 (−0.0029) | 0.9993 (−0.0003) |
| CodeRank | Code only | 0.6434 | 0.9935 | 0.9998 |
| CodeRank | Metadata + Code | 0.7410\*\*\* (+0.0976) | 0.9969\* (+0.0034) | 0.9998 (+0.0000) |
