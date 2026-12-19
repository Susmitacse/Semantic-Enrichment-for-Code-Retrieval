# Qwen2.5-Coder-7B reranking of CodeRankEmbed: paired t-tests

Paired t-test over queries; p-values Bonferroni-corrected within each family (dataset x metric). * p<0.05, ** p<0.01, *** p<0.001.

## apps -- vs. code-only reranking

| Metric | Baseline | Comparison | Baseline mean | Comparison mean | Δ | t | p (Bonf.) |
|---|---|---|---:|---:|---:|---:|---:|
| NDCG@3 | Code only | Code + metadata | 0.5919 | 0.5715 | -0.0204*** | -5.66 | <0.0001 |
| NDCG@3 | Code only | Code + metadata + tags | 0.5919 | 0.5827 | -0.0091** | -2.94 | 0.0065 |
| NDCG@10 | Code only | Code + metadata | 0.6046 | 0.5862 | -0.0185*** | -6.26 | <0.0001 |
| NDCG@10 | Code only | Code + metadata + tags | 0.6046 | 0.5965 | -0.0081** | -3.28 | 0.0021 |
| Recall@100 | Code only | Code + metadata | – | – | 0.0000 | – | – |
| Recall@100 | Code only | Code + metadata + tags | – | – | 0.0000 | – | – |

## synthetic-text2sql -- vs. code-only reranking

| Metric | Baseline | Comparison | Baseline mean | Comparison mean | Δ | t | p (Bonf.) |
|---|---|---|---:|---:|---:|---:|---:|
| NDCG@3 | Code only | Code + metadata | 0.5783 | 0.7231 | 0.1448*** | 47.74 | <0.0001 |
| NDCG@3 | Code only | Code + metadata + tags | 0.5783 | 0.7325 | 0.1542*** | 51.59 | <0.0001 |
| NDCG@10 | Code only | Code + metadata | 0.6109 | 0.7485 | 0.1376*** | 52.20 | <0.0001 |
| NDCG@10 | Code only | Code + metadata + tags | 0.6109 | 0.7578 | 0.1469*** | 55.76 | <0.0001 |
| Recall@100 | Code only | Code + metadata | – | – | 0.0000 | – | – |
| Recall@100 | Code only | Code + metadata + tags | – | – | 0.0000 | – | – |
