# Data

The LLM annotations used in the paper, gzip-compressed. The datasets
themselves (queries, corpus, relevance judgements) are **not** stored here:
they come from the [CoIR](https://github.com/CoIR-team/coir) benchmark and are
downloaded from Hugging Face at run time.

| File | Contents | Records | Size |
|---|---|---:|---:|
| `apps_enriched_metadata.jsonl.gz` | APPS annotations, full corpus | 8,765 | 4.5 MB (19 MB unpacked) |
| `synthetic-text2sql_enriched_metadata.jsonl.gz` | Synthetic-Text2SQL annotations, full corpus | 105,851 | 20 MB (111 MB unpacked) |

Unpack before running anything:

```bash
gunzip -k data/*.jsonl.gz
```

## Record format

One JSON object per line:

```json
{"dataset": "apps", "task_type": "text_to_code", "doc_id": "d1",
 "code": "<corpus document>",
 "metadata": {"what_it_does": {...}, "input_output": {...},
              "algorithm_tags": [...], "query_variants": [...]}}
```

| Dataset | Description fields (D) | Tags (T) |
|---|---|---|
| APPS | `what_it_does` (high level, implementation, algorithm), `input_output`, `query_variants` | `algorithm_tags` |
| Synthetic-Text2SQL | `what_it_does` (high level, SQL logic, result), `database_elements`, `query_variants` | `sql_operation_tags` |

Which fields form D, T and the single-field groups of Fig. 3 is set in
[`src/retrievers/configs/retrieval_fields.yaml`](../src/retrievers/configs/retrieval_fields.yaml)
(retrieval) and [`src/rerankers/metadata_fields.py`](../src/rerankers/metadata_fields.py)
(reranking).

## Failed generations

A document whose generation failed has `{"metadata": {"generation_error": ...}}`
(APPS: 10 of 8,765; Synthetic-Text2SQL: 1,792 of 105,851). It contributes no
annotation text, so in the description + code representations it is indexed
by its code alone.

## Regenerating

See "Optional: regenerate the annotations" in the main [README](../README.md).
