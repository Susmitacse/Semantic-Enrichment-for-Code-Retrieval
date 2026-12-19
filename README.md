# Metadata-Enriched Code Retrieval and Reranking

Code, prompts, generated metadata and results for our study of whether
**LLM-generated, document-side metadata** improves first-stage **code / SQL
retrieval** and **LLM reranking**.

Each corpus document (a code solution or an SQL query) is annotated once,
offline, by an LLM with structured metadata: a natural-language description of
what it does, its input/output or database elements, tags, and possible search
queries. The metadata is indexed together with the code, and can also be shown
to an LLM reranker next to the code. Queries are never changed.

```
 offline, once per document:
   code / SQL ──► Qwen2.5-Coder-14B ──► metadata ──► index (code | code + metadata | ...)

 online, per query:
   query ──► first-stage retriever ──► top-100 ──► Qwen2.5-Coder-7B reranker ──► final ranking
                                                   (sees code, or code + metadata (+ tags))
```

| Stage | What | Models |
|---|---|---|
| 1. Metadata generation | Structured JSON metadata per corpus document | Qwen2.5-Coder-14B-Instruct |
| 2. First-stage retrieval | Dense, sparse and RRF retrieval over different text representations | e5-base-v2, BGE-M3, jina-code-embeddings-0.5b, SFR-Embedding-Code-400M_R, CodeRankEmbed, BM25 |
| 3. Reranking | Pointwise yes/no relevance judgement of the top-100 | Qwen2.5-Coder-7B-Instruct |

**Datasets** (from the [CoIR](https://github.com/CoIR-team/coir) benchmark, test split):

| Dataset | Task | Corpus documents | Test queries |
|---|---|---:|---:|
| APPS | text → Python code | 8,765 | 3,765 |
| Synthetic-Text2SQL | text → SQL | 105,851 | 5,851 |

Headline results and the annotation cost / efficiency numbers are in
**[RESULTS.md](RESULTS.md)**.

---

## Repository layout

```
generate_metadata.py      Stage 1: metadata generation (entry point)
retrieve.py               Stage 2: first-stage retrieval (entry point)
rerank.py                 Stage 3: LLM pointwise reranking (entry point)
generate_doc2query.py     Baseline: doc2query query generation
generate_hyde.py          Baseline: HyDE hypothetical-document generation

prompts/                  All prompt templates (metadata, reranking, doc2query, HyDE)  -> prompts/README.md
src/
  generation/             metadata generation: runner, LLM call, prompt building, JSON/schema repair
  retrievers/             dense (FAISS), BM25 (bm25s) and RRF retrievers; text builder that assembles
                          each representation; configs/retrieval_fields.yaml defines the field groups
  rerankers/              pointwise reranker, metadata-field formatting, prompt construction/truncation
  baselines/              doc2query and HyDE generation and retrieval
  llms/                   shared LLM client (OpenAI-compatible API, local Hugging Face, HF Inference)
  utils/                  metrics, cost/latency tracking, retries, IO
scripts/                  shell wrappers that reproduce the experiment grids; YAML config runner
configs/                  example YAML configs, one per stage
data/                     generated metadata, doc2query and HyDE outputs  -> data/README.md
analysis/                 significance tests, tables, figure scripts and their outputs  -> analysis/README.md
RESULTS.md                headline results, annotation cost and efficiency
```

## Setup

Tested with Python 3.10 on Linux, with one NVIDIA GPU (RTX A6000 / RTX 5000 Ada)
for the dense encoders.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The CoIR datasets are downloaded from Hugging Face on first use.

**LLM access.** Metadata generation and reranking call an OpenAI-compatible
completions endpoint. In our experiments this was a university-hosted vLLM
gateway; its key is read from

```bash
export IDA_LLM_API_KEY=...            # key for the OpenAI-compatible endpoint
```

For reranking, point `--ida_base_url` at your own server (for example a local
`vllm serve Qwen/Qwen2.5-Coder-7B-Instruct`). Without an endpoint, all
generation scripts and `rerank.py` accept `--llm_backend local_hf`, which loads
the model with Hugging Face `transformers` and runs it locally (add
`--tokenizer_name` if it differs from the model name). `rerank.py` also
supports `--llm_backend hf_text` / `hf_chat` (Hugging Face Inference Providers,
needs `HF_TOKEN`).

You do **not** need an LLM to reproduce the retrieval experiments: the
generated APPS metadata is included in `data/`, and the Synthetic-Text2SQL
metadata can be regenerated (see [data/README.md](data/README.md)).

---

## 1. Metadata generation

```bash
python generate_metadata.py \
  --dataset apps \
  --gen_model qwen-2.5-coder-14b-instruct \
  --output_dir data/text_to_code/apps_w_io \
  --max_input_chars -1 \
  --max_new_tokens 500

python generate_metadata.py \
  --dataset synthetic-text2sql \
  --gen_model qwen-2.5-coder-14b-instruct \
  --output_dir data/text_to_code \
  --max_input_chars -1 \
  --max_new_tokens 500
```

One LLM call per corpus document, with a dataset-specific prompt
(`prompts/metadata/<task_type>/<dataset>.txt`). The output is a JSONL file with
one record per document: `{"doc_id", "code", "metadata": {...}}`. Runs are
resumable: a rerun only processes documents that are missing or failed.

Metadata fields:

| APPS (text → code) | Synthetic-Text2SQL (text → SQL) |
|---|---|
| `what_it_does` (high level / implementation / algorithm) | `what_it_does` (high level / SQL logic / result) |
| `input_output` (formats + examples) | `database_elements` (tables, columns) |
| `algorithm_tags` | `sql_operation_tags` |
| `query_variants` | `query_variants` |

## 2. First-stage retrieval

```bash
python retrieve.py \
  --dataset apps \
  --metadata_path data/text_to_code/apps_w_io/apps_enriched_metadata.jsonl \
  --encoder_model intfloat/e5-base-v2 \
  --retriever dense \
  --representation code metadata metadata_code metadata_tags_code \
  --results_dir retrieval_results/apps/e5-base
```

`--retriever`: `dense` (FAISS, exact inner-product search), `sparse` (BM25 via
`bm25s`, Lucene variant, k1 = 1.5, b = 0.75), `rrf` (reciprocal-rank fusion of
a code ranking and a metadata ranking from the same encoder),
`rrf_dense_sparse`, `hyde`, `hyde_rrf_dense_sparse`.

`--representation` is the text indexed for each document (several can be given
in one run):

| Value | Indexed text | Label in the figures |
|---|---|---|
| `code` | code only (baseline) | Code |
| `metadata` | generated description only | Desc |
| `metadata_tags` | description + tags | Desc+Tags |
| `metadata_code` | description + code (**proposed for retrieval**) | Code+Desc |
| `metadata_tags_code` | description + tags + code | Code+Desc+Tags |
| `field:<group>` | one metadata field group only | field ablation |
| `field_code:<group>` | one metadata field group + code | field ablation |
| `doc2query`, `doc2query_code` | doc2query queries (+ code) | baseline |

Field groups (`src/retrievers/configs/retrieval_fields.yaml`): APPS
`what_it_does`, `input_output`, `query_variants`, `tags`; Synthetic-Text2SQL
`what_it_does`, `query_variants`, `database_elements`, `operation_tags`.

Encoders (`--encoder_model`): `intfloat/e5-base-v2`, `BAAI/bge-m3`,
`jinaai/jina-code-embeddings-0.5b`, `Salesforce/SFR-Embedding-Code-400M_R`,
`nomic-ai/CodeRankEmbed`. E5 gets its `query: ` / `passage: ` prefixes and
CodeRankEmbed its required query prefix (`Represent this query for searching
relevant code: `); the other models take raw text.

Each run writes, per representation, `*_ranked_results.json` (the ranking for
every query), `*_metrics.json` (NDCG, MAP, Recall and P at 1, 3, 5, 10, 100 and
1000, plus timing: corpus encoding, index build, per-query encoding and search
latency with p50/p95/p99) and a debug file with the top-20 of a few queries.

## 3. Reranking

```bash
python rerank.py \
  --dataset apps \
  --metadata_path data/text_to_code/apps_w_io/apps_enriched_metadata.jsonl \
  --first_stage_results retrieval_results/apps/e5-base/apps_metadata_plus_code_intfloat__e5-base-v2_ranked_results.json \
  --mode code_only code_metadata code_metadata_tags \
  --llm_backend ida --llm_model qwen-2.5-coder-7b-instruct \
  --tokenizer_name Qwen/Qwen2.5-Coder-7B-Instruct \
  --top_k_in 100 --top_k_out 100 --batch_size 100 \
  --results_dir results/reranking/apps/e5-base
```

Each (query, candidate) pair is judged independently with a yes/no prompt. The
candidate's score is P(yes) / (P(yes) + P(no)) from the next-token
log-probabilities, and the top-100 is re-sorted by that score.

| `--mode` | Reranker sees |
|---|---|
| `code_only` | query + candidate code (baseline) |
| `code_metadata` | query + code + generated description |
| `code_metadata_tags` | query + code + description + tags (**proposed for reranking**) |

`--batch_size` is the number of concurrent LLM requests; it does not change the
scores.

## Reproducing the paper experiments

| Experiment | Command |
|---|---|
| Retrieval, any encoder and representations | `scripts/run_retrieval.sh <dataset> <metadata_path> <encoder> <retriever> <representations...>` |
| Retrieval, RRF and field ablation for the code encoders (SFR, CodeRankEmbed) | `scripts/run_code_retrievers.sh` |
| Single-field ablation, all 6 retrievers, both datasets | `scripts/run_field_ablation.sh` |
| Reranking grid (Qwen2.5-Coder-7B, all retrievers and reranker inputs) | `scripts/run_reranking_scheduler.sh` (one run: `scripts/run_reranking.sh`) |
| Significance tests, tables and figures | see [analysis/README.md](analysis/README.md) |

Each script's header documents its arguments. Every stage can also be run from
a YAML file that spells out its flags (examples in `configs/`):

```bash
python scripts/run_experiment.py --config configs/retrieval_apps_e5base.yaml
python scripts/run_experiment.py --config configs/reranking_apps_e5base.yaml --dry_run   # print the command only
```

Generated outputs (`cache/`, `retrieval_results/`, `results/`, `RERANK/`,
`logs/`) are not tracked; the commands above recreate them.

## Evaluation and statistics

Metrics are computed with `pytrec_eval` against the CoIR relevance judgements.
Significance is a two-sided paired t-test over queries
(`scipy.stats.ttest_rel`) with Bonferroni correction within each family of
comparisons (each table states its family). All test outputs are in
`analysis/significance/` and `analysis/field_ablation/`.

## Prompts

All prompt templates are plain-text files in [`prompts/`](prompts/README.md):
metadata generation (one per dataset), the three reranking prompts, and the
doc2query and HyDE baseline prompts.
