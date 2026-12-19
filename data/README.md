# Data

LLM-generated annotations used in the experiments. The datasets themselves
(queries, corpus, relevance judgements) are **not** stored here; they come from
the CoIR benchmark and are downloaded from Hugging Face at run time.

All files are JSONL: one JSON object per line.

## Metadata (the proposed annotations)

| File | Contents | Records |
|---|---|---:|
| `text_to_code/apps_w_io/apps_enriched_metadata.jsonl` | APPS metadata, full corpus | 8,765 |
| `samples/synthetic-text2sql_enriched_metadata_sample.jsonl` | Synthetic-Text2SQL metadata, first 300 records | 300 |

Record format:

```json
{"dataset": "apps", "task_type": "text_to_code", "doc_id": "d1",
 "code": "<corpus document>",
 "metadata": {"what_it_does": {...}, "input_output": {...},
              "algorithm_tags": [...], "query_variants": [...]}}
```

Synthetic-Text2SQL records have the fields `what_it_does`,
`database_elements`, `sql_operation_tags` and `query_variants`. A document
whose generation failed has `{"metadata": {"generation_error": ...}}` instead
(APPS: 10 of 8,765; Synthetic-Text2SQL: 1,792 of 105,851). Such documents
contribute no metadata text, so in the code + metadata representations they are
indexed by their code alone.

**Full Synthetic-Text2SQL metadata.** The full file (105,851 records, 111 MB)
is larger than GitHub's 100 MB file limit, so only the 300-record sample is
included. Regenerate the full file with:

```bash
python generate_metadata.py --dataset synthetic-text2sql \
  --gen_model qwen-2.5-coder-14b-instruct \
  --output_dir data/text_to_code --max_input_chars -1 --max_new_tokens 500
# writes data/text_to_code/synthetic-text2sql_enriched_metadata.jsonl
```

Generation is resumable and can be run with a local model instead of an API
(`--llm_backend local_hf`); see the main README.

## Baselines

| File | Contents |
|---|---|
| `generated/doc2query/apps_doc2query.jsonl` | doc2query search queries for each APPS document (`metadata.doc2query.queries`) |
| `samples/synthetic-text2sql_doc2query_sample.jsonl` | first 300 Synthetic-Text2SQL doc2query records (full file 101 MB; regenerate with `generate_doc2query.py --dataset synthetic-text2sql`) |
| `generated/hyde/apps_hyde.jsonl` | HyDE hypothetical solution for each APPS test query (`query_id`, `query_text`, `hypothetical_code`) |
| `generated/hyde/synthetic-text2sql_hyde.jsonl` | the same for Synthetic-Text2SQL |
| `generated/*/*_cost.json` | per-call token usage and wall-clock time recorded during generation |
| `generated/*/*_generation.log` | generation logs |

`apps_doc2query.jsonl` contains repeated records for some documents because
the run was resumed. The loader (`src/utils/io_utils.load_metadata_jsonl`)
keeps the last record for each `doc_id`, which is what the experiments used.

## Annotation statistics

Measured on the files above (token counts with the Qwen2.5-Coder-14B
tokenizer):

| | APPS | Synthetic-Text2SQL |
|---|---:|---:|
| Documents annotated (LLM calls) | 8,765 | 105,851 |
| Mean annotation length (tokens) | 346 | 189 |
| Mean document length (tokens) | 179 | 31 |
| Annotation / document length | 1.9× | 6.1× |

See [RESULTS.md](../RESULTS.md) for the full cost and efficiency analysis.
