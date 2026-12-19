# Annotation cost and efficiency

Annotation model: Qwen2.5-Coder-14B-Instruct; tokens counted with `Qwen/Qwen2.5-Coder-14B-Instruct`.

| | apps | synthetic-text2sql |
|---|---:|---:|
| LLM calls (one per document) | 8,765 | 105,851 |
| Failed generations | 10 | 1,792 |
| Input tokens, total | 8,122,338 | 54,373,196 |
| Input tokens per call | 927 | 514 |
| Output tokens, total | 3,032,601 | 19,691,534 |
| Annotation length (tokens, mean) | 346 | 189 |
| Annotation length (characters, mean) | 1453 | 828 |
| Document length (tokens, mean) | 179 | 31 |
| Annotation / document length | 1.9x | 6.0x |

## Index size and timing: Code -> Code|Desc

From each run's *_metrics.json. Index size: the retriever's cached index files (dense: embeddings + FAISS; BM25: bm25s index directory); – = not recorded for that run. "cached" = the embeddings were reused from an earlier run, so no encoding time was measured.

### apps

| Retriever | Index (MB) | Corpus encoding (s) | Index build (s) | Query encoding (ms/query) | Search (ms/query) |
|---|---|---|---|---|---|
| E5-Base | – → – | cached → 40.28 | 0.21 → 0.15 | 4.74 → 4.84 | 1.07 → 0.98 |
| BGE-M3 | – → – | 78.28 → 181.15 | 0.17 → 0.17 | 20.36 → 20.48 | 1.27 → 1.24 |
| Jina-Code | – → – | cached → 69.44 | 0.08 → 0.19 | 6.54 → 6.55 | 1.10 → 1.13 |
| CodeRankEmbed | 51.45 → 51.45 | 55.09 → 102.71 | 0.26 → 1.70 | 11.70 → 11.70 | 0.04 → 0.03 |
| BM25 | – → – | n/a → n/a | 0.78 → 0.73 | n/a → n/a | 0.98 → 1.89 |

### synthetic-text2sql

| Retriever | Index (MB) | Corpus encoding (s) | Index build (s) | Query encoding (ms/query) | Search (ms/query) |
|---|---|---|---|---|---|
| E5-Base | – → – | 72.75 → 297.25 | 4.15 → 1.88 | 0.40 → 0.41 | 12.77 → 13.11 |
| BGE-M3 | – → – | 231.75 → 844.55 | 2.41 → 3.08 | 1.35 → 1.34 | 15.71 → 16.32 |
| Jina-Code | – → – | cached → 444.16 | 0.14 → 4.63 | 4.01 → 4.06 | 14.52 → 14.57 |
| CodeRankEmbed | 621.43 → 621.43 | 81.34 → 373.80 | 3.13 → 5.97 | 0.54 → 0.53 | 0.18 → 0.20 |
| BM25 | – → – | n/a → n/a | 2.60 → 3.65 | n/a → n/a | 2.66 → 1.38 |

