# Significance vs. code-only baseline (all saved runs)

Paired t-test on shared query ids; Bonferroni-corrected within each setting (every method x metric row of that setting). Cells: method mean (delta vs. the setting's code-only baseline). Stars: * p<.05, ** p<.01, *** p<.001 (corrected); no star = not significant. A starred negative delta is a significant *drop*.

## Retrieval (baseline: code_only retrieval, same retriever)


## Reranking (baseline: code-only reranking of the same run family)

### Reranking -- apps

| setting | method | N | ndcg_cut_3 | NDCG@10 |
|---|---|---:|---:|---:|
| RERANK final / e5-base | retr:code + rerank:code *(baseline)* | 3765 | 0.3219 | 0.3252 |
| RERANK final / e5-base | retr:metadata_code + rerank:code | 3765 | 0.4589*** (+0.1370) | 0.4647*** (+0.1394) |
| RERANK final / e5-base | retr:metadata_tags_code + rerank:code | 3765 | 0.4498*** (+0.1280) | 0.4562*** (+0.1310) |
| RERANK final / e5-base | retr:metadata_code + rerank:code_metadata | 3765 | 0.4487*** (+0.1268) | 0.4573*** (+0.1321) |
| RERANK final / e5-base | retr:metadata_code + rerank:code_metadata_tags | 3765 | 0.4562*** (+0.1344) | 0.4639*** (+0.1387) |
| RERANK final / bge-m3 | retr:code + rerank:code *(baseline)* | 3765 | 0.3948 | 0.3999 |
| RERANK final / bge-m3 | retr:metadata_code + rerank:code | 3765 | 0.5553*** (+0.1604) | 0.5662*** (+0.1663) |
| RERANK final / bge-m3 | retr:metadata_tags_code + rerank:code | 3765 | 0.5470*** (+0.1522) | 0.5581*** (+0.1582) |
| RERANK final / bge-m3 | retr:metadata_code + rerank:code_metadata | 3765 | 0.5362*** (+0.1414) | 0.5487*** (+0.1489) |
| RERANK final / bge-m3 | retr:metadata_code + rerank:code_metadata_tags | 3765 | 0.5461*** (+0.1512) | 0.5579*** (+0.1580) |
| RERANK final / jina-code-0.5b | retr:code + rerank:code *(baseline)* | 3765 | 0.7497 | 0.7880 |
| RERANK final / jina-code-0.5b | retr:metadata_code + rerank:code | 3765 | 0.7487 (-0.0010) | 0.7860 (-0.0020) |
| RERANK final / jina-code-0.5b | retr:metadata_tags_code + rerank:code | 3765 | 0.7496 (-0.0001) | 0.7871 (-0.0009) |
| RERANK final / jina-code-0.5b | retr:metadata_code + rerank:code_metadata | 3765 | 0.7104*** (-0.0394) | 0.7493*** (-0.0387) |
| RERANK final / jina-code-0.5b | retr:metadata_code + rerank:code_metadata_tags | 3765 | 0.7319** (-0.0179) | 0.7693*** (-0.0186) |
| RERANK final / bm25 | retr:code + rerank:code *(baseline)* | 3765 | 0.0462 | 0.0463 |
| RERANK final / bm25 | retr:metadata_code + rerank:code | 3765 | 0.3776*** (+0.3313) | 0.3821*** (+0.3358) |
| RERANK final / bm25 | retr:metadata_tags_code + rerank:code | 3765 | 0.3771*** (+0.3309) | 0.3818*** (+0.3355) |
| RERANK final / bm25 | retr:metadata_code + rerank:code_metadata | 3765 | 0.3691*** (+0.3229) | 0.3745*** (+0.3282) |
| RERANK final / bm25 | retr:metadata_code + rerank:code_metadata_tags | 3765 | 0.3750*** (+0.3288) | 0.3798*** (+0.3335) |
| pointwise IDA (dense e5) | rerank:code_only *(baseline)* | 3765 | 0.3092 | 0.3143 |
| pointwise IDA (dense e5) | rerank:metadata_only | 3765 | 0.0100*** (-0.2993) | 0.0224*** (-0.2919) |
| pointwise IDA (dense e5) | rerank:metadata_plus_code | 3765 | 0.4079*** (+0.0987) | 0.4166*** (+0.1023) |
| pointwise IDA (dense e5) | rerank:metadata_plus_code + tags | 3765 | 0.4281*** (+0.1188) | 0.4333*** (+0.1190) |
| pointwise IDA (dense e5) | rerank:metadata_plus_code (dense/ rerun) | 3765 | 0.0014*** (-0.3079) | 0.0019*** (-0.3124) |
| pointwise top3 b8 (dense e5) | rerank:code_only *(baseline)* | 3765 | 0.0010 | 0.0013 |
| pointwise top3 b8 (dense e5) | rerank:metadata_only | 3765 | 0.0101*** (+0.0091) | 0.0274*** (+0.0261) |
| pointwise top3 b8 (dense e5) | rerank:metadata_plus_code | 3765 | 0.0011 (+0.0001) | 0.0017 (+0.0004) |
| pointwise local HF tok8192 | rerank:code_only *(baseline)* | 3765 | 0.3088 | 0.3145 |
| pointwise local HF tok8192 | rerank:metadata_only | 3765 | 0.0046*** (-0.3041) | 0.0212*** (-0.2933) |
| pointwise local HF tok8192 | rerank:metadata_plus_code | 3765 | 0.4084*** (+0.0997) | 0.4173*** (+0.1028) |
| listwise (dense e5) | rerank:code_only *(baseline)* | 3765 | 0.1265 | 0.1409 |
| listwise (dense e5) | rerank:metadata_only | 3765 | 0.1102* (-0.0163) | 0.1389 (-0.0020) |
| listwise (dense e5) | rerank:metadata_plus_code | 3765 | 0.2233*** (+0.0968) | 0.2257*** (+0.0849) |
| final / dense e5 (ida b8) | rerank:code *(baseline)* | 3765 | 0.3235 | 0.3262 |
| final / dense e5 (ida b8) | rerank:metadata_plus_code | 3765 | 0.4545*** (+0.1310) | 0.4615*** (+0.1353) |
| final / dense e5 (ida b8) | rrf retr + rerank:metadata_code | 3765 | 0.4713*** (+0.1479) | 0.4788*** (+0.1525) |
| final / sparse (tok32768 b300) | rerank:code_only *(baseline)* | 3765 | 0.0467 | 0.0469 |
| final / sparse (tok32768 b300) | rerank:metadata_plus_code | 3765 | 0.3763*** (+0.3295) | 0.3808*** (+0.3339) |

### Reranking -- synthetic-text2sql

| setting | method | N | ndcg_cut_3 | NDCG@10 |
|---|---|---:|---:|---:|
| RERANK final / e5-base | retr:code + rerank:code *(baseline)* | 5851 | 0.6281 | 0.6538 |
| RERANK final / e5-base | retr:metadata_code + rerank:code | 5851 | 0.6373* (+0.0092) | 0.6651*** (+0.0113) |
| RERANK final / e5-base | retr:metadata_tags_code + rerank:code | 5851 | 0.6342 (+0.0060) | 0.6611 (+0.0073) |
| RERANK final / e5-base | retr:metadata_code + rerank:code_metadata | 5851 | 0.7265*** (+0.0984) | 0.7492*** (+0.0954) |
| RERANK final / e5-base | retr:metadata_code + rerank:code_metadata_tags | 5851 | 0.7294*** (+0.1012) | 0.7535*** (+0.0998) |
| RERANK final / bge-m3 | retr:code + rerank:code *(baseline)* | 5851 | 0.6234 | 0.6473 |
| RERANK final / bge-m3 | retr:metadata_code + rerank:code | 5851 | 0.6225 (-0.0008) | 0.6501 (+0.0029) |
| RERANK final / bge-m3 | retr:metadata_tags_code + rerank:code | 5851 | 0.6387*** (+0.0153) | 0.6653*** (+0.0180) |
| RERANK final / bge-m3 | retr:metadata_code + rerank:code_metadata | 5851 | 0.7241*** (+0.1007) | 0.7481*** (+0.1008) |
| RERANK final / bge-m3 | retr:metadata_code + rerank:code_metadata_tags | 5851 | 0.7276*** (+0.1042) | 0.7517*** (+0.1044) |
| RERANK final / jina-code-0.5b | retr:code + rerank:code *(baseline)* | 5851 | 0.6227 | 0.6531 |
| RERANK final / jina-code-0.5b | retr:metadata_code + rerank:code | 5851 | 0.6325** (+0.0098) | 0.6624** (+0.0093) |
| RERANK final / jina-code-0.5b | retr:metadata_tags_code + rerank:code | 5851 | 0.6362*** (+0.0135) | 0.6663*** (+0.0132) |
| RERANK final / jina-code-0.5b | retr:metadata_code + rerank:code_metadata | 5851 | 0.7247*** (+0.1020) | 0.7488*** (+0.0957) |
| RERANK final / jina-code-0.5b | retr:metadata_code + rerank:code_metadata_tags | 5851 | 0.7299*** (+0.1072) | 0.7554*** (+0.1023) |
| RERANK final / bm25 | retr:code + rerank:code *(baseline)* | 5851 | 0.3785 | 0.3840 |
| RERANK final / bm25 | retr:metadata_code + rerank:code | 5851 | 0.6444*** (+0.2658) | 0.6704*** (+0.2863) |
| RERANK final / bm25 | retr:metadata_tags_code + rerank:code | 5851 | 0.6223*** (+0.2437) | 0.6501*** (+0.2661) |
| RERANK final / bm25 | retr:metadata_code + rerank:code_metadata | 5851 | 0.7234*** (+0.3448) | 0.7457*** (+0.3617) |
| RERANK final / bm25 | retr:metadata_code + rerank:code_metadata_tags | 5851 | 0.7270*** (+0.3485) | 0.7500*** (+0.3660) |
| pointwise IDA (dense e5) | rerank:code_only *(baseline)* | 5851 | 0.6309 | 0.6544 |
| pointwise IDA (dense e5) | rerank:metadata_only | 5851 | 0.0026*** (-0.6283) | 0.0054*** (-0.6490) |
| pointwise IDA (dense e5) | rerank:metadata_plus_code | 5851 | 0.6394* (+0.0086) | 0.6646** (+0.0103) |
| pointwise IDA (dense e5) | rerank:metadata_plus_code + tags | 5851 | 0.7303*** (+0.0995) | 0.7533*** (+0.0989) |
| final / sparse (tok32768 b300) | rerank:code_only *(baseline)* | 5851 | 0.3789 | 0.3850 |
| final / sparse (tok32768 b300) | rerank:metadata_plus_code | 5851 | 0.7253*** (+0.3464) | 0.7482*** (+0.3632) |
| final / dense (tok32768 b300) | rerank:code_only *(baseline)* | 5851 | 0.6187 | 0.6494 |
| final / dense (tok32768 b300) | rerank:metadata_plus_code | 5851 | 0.7297*** (+0.1110) | 0.7524*** (+0.1030) |
| final / dense (tok32768 b300) | rrf_dense retr + rerank:metadata_plus_code | 5851 | 0.7326*** (+0.1139) | 0.7560*** (+0.1066) |
