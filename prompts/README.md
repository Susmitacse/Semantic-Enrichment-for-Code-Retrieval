# Prompts

All prompt templates used in the experiments, as plain text. They are Python
`str.format` templates: single-brace names such as `{doc_text}` or `{query}`
are filled in at run time, and `{{` / `}}` are escaped braces that reach the
model as single `{` and `}`. No system prompt is used; the whole instruction is
in the template.

## Metadata generation (`metadata/`)

Generates structured, document-side metadata for each corpus document, once
per document. Model: **Qwen2.5-Coder-14B-Instruct**. Slot: `{doc_text}` = the
corpus code or SQL query. Loaded by `src/generation/prompt_loader.py`.

| File | Dataset | Output fields |
|---|---|---|
| `text_to_code/apps.txt` | APPS (text → code) | `what_it_does` (high level / implementation / algorithm), `input_output` (formats + examples), `algorithm_tags`, `query_variants` |
| `text_to_sql/synthetic_text2sql.txt` | Synthetic-Text2SQL (text → SQL) | `what_it_does` (high level / SQL logic / result), `database_elements` (tables, columns), `sql_operation_tags`, `query_variants` |

The prompts under `code_to_code/` and `hybrid_code/` (CodeTrans, CodeFeedback,
StackOverflow-QA) belong to further CoIR tasks and are not used in the paper's
experiments.

## Reranking (`reranking/`)

Pointwise yes/no relevance judgement for each (query, candidate) pair. Model:
**Qwen2.5-Coder-7B-Instruct**. Built by `src/rerankers/prompt_builder.py`,
which truncates the document to fit the token budget.

| File | Slots | Reranker sees |
|---|---|---|
| `code_only.txt` | `{query}`, `{document}` | query + candidate code (baseline) |
| `code_metadata.txt` | `{query}`, `{document}`, `{metadata}` | + generated description |
| `code_metadata_tags.txt` | `{query}`, `{document}`, `{metadata}`, `{tags}` | + description + tags (proposed) |

`{metadata}` holds the description fields (functionality, implementation / SQL
logic, algorithm, input/output); `{tags}` holds the tag list. Field selection
is in `src/rerankers/metadata_fields.py`.

## Baselines

| Folder | Method | Slot | Model |
|---|---|---|---|
| `doc2query/` | doc2query: generate search queries for each document; they are indexed with (or instead of) the code | `{doc_text}` | Qwen2.5-Coder-14B-Instruct |
| `hyde/` | HyDE: generate a hypothetical solution for each query and retrieve with it | `{query_text}` | Qwen2.5-Coder-14B-Instruct |
