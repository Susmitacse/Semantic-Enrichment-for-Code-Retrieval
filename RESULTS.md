# Results

Test split of each dataset: APPS 3,765 queries, Synthetic-Text2SQL 5,851
queries. Significance: paired t-test over queries, Bonferroni-corrected;
`*` p < .05, `**` p < .01, `***` p < .001, no star = not significant. Full
tables (all metrics, all comparisons) are in [`analysis/results/`](analysis/results);
see the main [README](README.md#reproduce-the-paper) for how each is produced.

## 1. First-stage retrieval: code vs. metadata + code

NDCG@10 (Table 2). Source: `analysis/results/table2_retrieval.md`.

| Retriever | APPS: code | APPS: metadata + code | Text2SQL: code | Text2SQL: metadata + code |
|---|---:|---:|---:|---:|
| e5-base-v2 | 0.115 | 0.189 *** | 0.547 | 0.699 *** |
| BGE-M3 | 0.147 | 0.269 *** | 0.480 | 0.670 *** |
| jina-code-embeddings-0.5b | 0.836 | 0.845 * | 0.684 | 0.749 *** |
| CodeRankEmbed | 0.234 | 0.321 *** | 0.643 | 0.741 *** |
| BM25 | 0.010 | 0.142 *** | 0.173 | 0.662 *** |

Adding the generated metadata to the indexed code improves retrieval for every
retriever on both datasets, significantly in all 10 cases (Bonferroni over the
3 metrics of Table 2). The smallest gain is jina-code on APPS (+0.009 from an
already high 0.836), which is not significant under the stricter 42-comparison
correction of Fig. 3.
The single-field ablation (Fig. 3, `analysis/results/fig3_retrieval_significance.csv`)
shows that the input/output description carries most of the gain on APPS, and
the "what it does" description and query variants on Synthetic-Text2SQL.

## 2. Reranking: what the reranker sees

Qwen2.5-Coder-7B pointwise reranking of the top-100 from the metadata + code
first stage. NDCG@10 (Table 3). Source: `analysis/results/table3_reranker_inputs.md`.

| Retriever | APPS: code | APPS: code + metadata + tags | Text2SQL: code | Text2SQL: code + metadata + tags |
|---|---:|---:|---:|---:|
| e5-base-v2 | 0.465 | 0.464 | 0.665 | 0.754 *** |
| BGE-M3 | 0.566 | 0.558 *** | 0.650 | 0.752 *** |
| jina-code-embeddings-0.5b | 0.786 | 0.769 *** | 0.662 | 0.755 *** |
| CodeRankEmbed | 0.605 | 0.597 ** | 0.611 | 0.758 *** |
| BM25 | 0.382 | 0.380 | 0.670 | 0.750 *** |

On Synthetic-Text2SQL, showing the metadata and tags to the reranker raises
NDCG@10 by 0.08–0.15 for every retriever. On APPS it gives no gain (changes of
−0.017 to −0.001; significant drops for three retrievers). Compared with the
first stage alone (section 1), reranking with code + metadata + tags raises
NDCG@10 for every retriever except jina-code on APPS (e.g. e5-base-v2: APPS
0.189 → 0.464, Text2SQL 0.699 → 0.754). A metadata-enriched first stage also
helps a reranker that sees only the code
(Table 4, `analysis/results/table4_code_only_reranking.md`).

## 3. Annotation cost and efficiency

Metadata is generated once per corpus document, offline, with
Qwen2.5-Coder-14B-Instruct.

### Annotation generation

| | APPS | Synthetic-Text2SQL |
|---|---:|---:|
| LLM calls (one per document) | 8,765 | 105,851 |
| Failed generations | 10 (0.1%) | 1,792 (1.7%) |
| Input tokens, total (mean per call) | 8.1M (927) | 54.4M (514) |
| Output tokens, total (mean per call) | 3.0M (346) | 19.7M (189) |

Token counts were obtained by re-tokenizing the generation prompts and the
saved outputs with the model's tokenizer
(`analysis/annotation_cost.py`); retries are not included.
Generation ran on a non-billed, university-hosted vLLM server, so there is no
monetary cost to report, and wall-clock generation time was not logged for
these runs.

### Annotation length

| | APPS | Synthetic-Text2SQL |
|---|---:|---:|
| Mean annotation length | 346 tokens (≈ 1,450 characters) | 189 tokens (≈ 830 characters) |
| Mean document length | 179 tokens | 31 tokens |
| Annotation / document | 1.9× | 6.0× |

### Index size

| Index | APPS: code → metadata + code | Text2SQL: code → metadata + code |
|---|---|---|
| Dense (FAISS, one vector per document) | unchanged (e.g. e5-base-v2: 26.9 MB) | unchanged |
| BM25 (bm25s) | 2.58 MB → 8.31 MB (3.2×) | 12.36 MB → 52.69 MB (4.3×) |
| BM25 postings | 192K → 889K | 1.33M → 6.36M |
| BM25 vocabulary | 26.7K → 33.3K terms | 55.2K → 59.2K terms |
| Stored annotation text | +18.8 MB | +111 MB |

### Preprocessing (corpus encoding) time

| Retriever | APPS: code → metadata + code | Text2SQL: code → metadata + code |
|---|---|---|
| BGE-M3 | 78 s → 181 s | 232 s → 845 s |
| CodeRankEmbed | 55 s → 103 s | 81 s → 374 s |
| e5-base-v2 | – | 73 s → 297 s |

Encoding is a one-time cost and is about 2× (APPS) and 3.6–4.6× (Text2SQL)
longer with metadata; building the index takes under 10 s in every case.

### Online retrieval latency

Metadata is added on the document side only, so queries are encoded exactly as
before.

| Retriever (dataset) | Query encoding, ms/query: code → metadata + code | Search, ms/query: code → metadata + code |
|---|---|---|
| e5-base-v2 (Text2SQL) | 0.40 → 0.41 | 12.8 → 13.1 |
| BGE-M3 (Text2SQL) | 1.35 → 1.34 | 15.7 → 16.3 |
| e5-base-v2 (APPS) | 4.74 → 4.84 | 1.07 → 0.98 |
| BM25 (APPS) | – | 0.98 → 1.89 |
| BM25 (Text2SQL) | – | 2.66 → 1.38 |

For dense retrievers the per-query latency is unchanged (differences under 1 ms);
BM25 search stays under 2 ms per query on average.

All timings come from the `efficiency` block of each run's `*_metrics.json`,
measured on a single NVIDIA RTX A6000 or RTX 5000 Ada GPU, so absolute times
are comparable only within a row.
