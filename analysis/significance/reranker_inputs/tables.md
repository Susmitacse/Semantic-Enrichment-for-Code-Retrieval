# Reranker input comparisons (first stage: metadata_code retrieval)

Paired t-test, Bonferroni-corrected over 3 comparisons x metrics per (dataset, retriever). Cells: first -> second (delta). Stars on delta: * p<.05, ** p<.01, *** p<.001 (corrected); no star = not significant.

## apps

| retriever | comparison | ndcg_cut_3 | NDCG@10 |
|---|---|---:|---:|
| e5-base [A] | code vs code+metadata | 0.4589 -> 0.4487 (-0.0102***) | 0.4647 -> 0.4573 (-0.0073**) |
| e5-base [B] | code vs code+metadata+tags | 0.4589 -> 0.4562 (-0.0026) | 0.4647 -> 0.4639 (-0.0007) |
| e5-base [C] | code+metadata vs code+metadata+tags | 0.4487 -> 0.4562 (+0.0076***) | 0.4573 -> 0.4639 (+0.0066***) |
| bge-m3 [A] | code vs code+metadata | 0.5553 -> 0.5362 (-0.0190***) | 0.5662 -> 0.5487 (-0.0175***) |
| bge-m3 [B] | code vs code+metadata+tags | 0.5553 -> 0.5461 (-0.0092**) | 0.5662 -> 0.5579 (-0.0083**) |
| bge-m3 [C] | code+metadata vs code+metadata+tags | 0.5362 -> 0.5461 (+0.0098***) | 0.5487 -> 0.5579 (+0.0092***) |
| jina-code-0.5b [A] | code vs code+metadata | 0.7487 -> 0.7104 (-0.0384***) | 0.7860 -> 0.7493 (-0.0367***) |
| jina-code-0.5b [B] | code vs code+metadata+tags | 0.7487 -> 0.7319 (-0.0169**) | 0.7860 -> 0.7693 (-0.0167***) |
| jina-code-0.5b [C] | code+metadata vs code+metadata+tags | 0.7104 -> 0.7319 (+0.0215***) | 0.7493 -> 0.7693 (+0.0201***) |
| bm25 [A] | code vs code+metadata | 0.3776 -> 0.3691 (-0.0085**) | 0.3821 -> 0.3745 (-0.0076***) |
| bm25 [B] | code vs code+metadata+tags | 0.3776 -> 0.3750 (-0.0025) | 0.3821 -> 0.3798 (-0.0023) |
| bm25 [C] | code+metadata vs code+metadata+tags | 0.3691 -> 0.3750 (+0.0060***) | 0.3745 -> 0.3798 (+0.0053***) |

## synthetic-text2sql

| retriever | comparison | ndcg_cut_3 | NDCG@10 |
|---|---|---:|---:|
| e5-base [A] | code vs code+metadata | 0.6373 -> 0.7265 (+0.0892***) | 0.6651 -> 0.7492 (+0.0842***) |
| e5-base [B] | code vs code+metadata+tags | 0.6373 -> 0.7294 (+0.0920***) | 0.6651 -> 0.7535 (+0.0885***) |
| e5-base [C] | code+metadata vs code+metadata+tags | 0.7265 -> 0.7294 (+0.0028) | 0.7492 -> 0.7535 (+0.0043) |
| bge-m3 [A] | code vs code+metadata | 0.6225 -> 0.7241 (+0.1015***) | 0.6501 -> 0.7481 (+0.0980***) |
| bge-m3 [B] | code vs code+metadata+tags | 0.6225 -> 0.7276 (+0.1051***) | 0.6501 -> 0.7517 (+0.1016***) |
| bge-m3 [C] | code+metadata vs code+metadata+tags | 0.7241 -> 0.7276 (+0.0035) | 0.7481 -> 0.7517 (+0.0036) |
| jina-code-0.5b [A] | code vs code+metadata | 0.6325 -> 0.7247 (+0.0922***) | 0.6624 -> 0.7488 (+0.0864***) |
| jina-code-0.5b [B] | code vs code+metadata+tags | 0.6325 -> 0.7299 (+0.0974***) | 0.6624 -> 0.7554 (+0.0930***) |
| jina-code-0.5b [C] | code+metadata vs code+metadata+tags | 0.7247 -> 0.7299 (+0.0053) | 0.7488 -> 0.7554 (+0.0066) |
| bm25 [A] | code vs code+metadata | 0.6444 -> 0.7234 (+0.0790***) | 0.6704 -> 0.7457 (+0.0753***) |
| bm25 [B] | code vs code+metadata+tags | 0.6444 -> 0.7270 (+0.0827***) | 0.6704 -> 0.7500 (+0.0796***) |
| bm25 [C] | code+metadata vs code+metadata+tags | 0.7234 -> 0.7270 (+0.0036) | 0.7457 -> 0.7500 (+0.0043) |
