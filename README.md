<div align="center">

# Semantic Enrichment for Code Retrieval

**Bridging the natural language–code gap with LLM-generated code descriptions**

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Retrieval](https://img.shields.io/badge/retrieval-dense%20%C2%B7%20BM25%20%C2%B7%20RRF-green)
![Reranking](https://img.shields.io/badge/reranking-LLM%20pointwise-purple)

[Overview](#overview) •
[Installation](#installation) •
[Quick start](#quick-start) •
[Usage](#usage) •
[Running all experiments](#running-all-experiments) •
[Repository structure](#repository-structure)

</div>

---

<a id="overview"></a>

## Overview

Natural-language queries and source code use different vocabularies. This
repository enriches every corpus document **once, offline**, with an
LLM-written description: what the code does, how it works, its input/output
(or the database tables it uses) and a few tags. The description is then used
in both stages of a retrieve-then-rerank pipeline:

```
                  ┌─────────────────────────────┐
  corpus code ───▶│ 1. Annotate                 │───▶ Code | Description | Tags
                  │    generate_metadata.py     │
                  │    one LLM call / document  │
                  └─────────────────────────────┘
                                 │
        query ───────────────────┼─────────────────────────────┐
                                 ▼                             ▼
                  ┌─────────────────────────────┐  ┌─────────────────────────────┐
                  │ 2. First-stage retrieval    │  │ 3. Rerank the top-k         │
                  │    retrieve.py              │─▶│    rerank.py                │───▶ ranking
                  │    dense · BM25 · RRF       │  │    LLM yes/no per document  │
                  │    over Code or Code|Desc   │  │    sees Code or Code|Desc|T │
                  └─────────────────────────────┘  └─────────────────────────────┘
```

| Stage | Supported / default models |
|---|---|
| Annotation | `Qwen2.5-Coder-14B-Instruct` (any OpenAI-compatible or local HF model) |
| Dense retrieval | `intfloat/e5-base-v2`, `BAAI/bge-m3`, `jinaai/jina-code-embeddings-0.5b`, `nomic-ai/CodeRankEmbed` (any Sentence-Transformers encoder) |
| Sparse retrieval | BM25 (`bm25s`) |
| Fusion | Reciprocal-rank fusion of the code and the description rankings |
| Reranking | `Qwen2.5-Coder-7B-Instruct`, pointwise; score = P(yes) / (P(yes) + P(no)) |

**Datasets.** Two [CoIR](https://github.com/CoIR-team/coir) tasks, downloaded
from Hugging Face at run time: **APPS** (8,765 documents, 3,765 test queries)
and **Synthetic-Text2SQL** (105,851 documents, 5,851 test queries). The
annotations of both corpora are included in [`data/`](data/README.md).

---

<a id="installation"></a>

## Installation

Python 3.10+. A GPU is needed only for the dense retrievers.

```bash
git clone https://github.com/Susmitacse/Semantic-Enrichment-for-Code-Retrieval.git
cd Semantic-Enrichment-for-Code-Retrieval

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

gunzip -k data/*.jsonl.gz
# -> data/apps_enriched_metadata.jsonl                (8,765 records)
# -> data/synthetic-text2sql_enriched_metadata.jsonl  (105,851 records)
```

---

<a id="quick-start"></a>

## Quick start

BM25 over the code alone and over description + code (CPU, a couple of minutes):

```bash
python retrieve.py --dataset apps \
  --metadata_path data/apps_enriched_metadata.jsonl \
  --retriever sparse --representation code metadata_code \
  --results_dir runs/retrieval/apps/bm25
```

Expected NDCG@10: **0.010** for `code` and **0.142** for `metadata_code`.

---

<a id="usage"></a>

## Usage

### Document representations

`retrieve.py --representation` takes one or more of:

| Value | Short | Indexed text |
|---|---|---|
| `code` | C | the code |
| `metadata` | D | the description |
| `metadata_tags` | DT | description + tags |
| `metadata_code` | DC | description + code |
| `metadata_tags_code` | DTC | description + tags + code |
| `field:<group>` | – | one description field, e.g. `field:input_output` |
| `field_code:<group>` | – | one description field + code |

Field groups — APPS: `what_it_does`, `input_output`, `query_variants`, `tags`;
Synthetic-Text2SQL: `what_it_does`, `query_variants`, `database_elements`,
`operation_tags`. The groups and the fields that make up D and T are defined in
[`src/retrievers/configs/retrieval_fields.yaml`](src/retrievers/configs/retrieval_fields.yaml).

### 1. Annotation — `generate_metadata.py`

The annotations are already in `data/`. To generate them again, or for another
CoIR dataset, behind an OpenAI-compatible endpoint:

```bash
export IDA_LLM_API_KEY=...                    # endpoint key
export LLM_BASE_URL=http://localhost:8000/v1
python generate_metadata.py --dataset apps \
  --gen_model qwen-2.5-coder-14b-instruct --output_dir data \
  --max_input_chars -1 --max_new_tokens 500
```

Generation is resumable (finished documents are skipped) and also runs on a
local model with `--llm_backend local_hf --gen_model Qwen/Qwen2.5-Coder-14B-Instruct`.
The record format is described in [`data/README.md`](data/README.md) and the
prompts in [`prompts/README.md`](prompts/README.md).

### 2. First-stage retrieval — `retrieve.py`

```bash
# dense retrieval over several representations in one call
python retrieve.py --dataset synthetic-text2sql \
  --metadata_path data/synthetic-text2sql_enriched_metadata.jsonl \
  --retriever dense --encoder_model jinaai/jina-code-embeddings-0.5b \
  --representation code metadata_code field_code:what_it_does \
  --results_dir runs/retrieval/synthetic-text2sql/jina-code

# reciprocal-rank fusion of the code ranking and the description + code ranking
python retrieve.py --dataset apps --metadata_path data/apps_enriched_metadata.jsonl \
  --retriever rrf --backend sparse --representation metadata_code \
  --results_dir runs/retrieval/apps/bm25
```

| Option | Default | Description |
|---|---|---|
| `--retriever` | `dense` | `dense`, `sparse` (BM25) or `rrf` |
| `--backend` | `dense` | retriever used for both RRF rankings |
| `--encoder_model` | `intfloat/e5-base-v2` | Sentence-Transformers encoder |
| `--representation` | `metadata metadata_code code` | see [Document representations](#document-representations) |
| `--batch_size` | `32` | encoding batch size |
| `--cache_dir` | `cache` | cached corpus embeddings and BM25 indexes |
| `--no_faiss` | off | exact search without FAISS |
| `--split` | `test` | CoIR split |

### 3. LLM reranking — `rerank.py`

The reranker calls an **OpenAI-compatible completions endpoint** that returns
token log-probabilities, e.g. a [vLLM](https://docs.vllm.ai) server:

```bash
# on a GPU machine
vllm serve Qwen/Qwen2.5-Coder-7B-Instruct --served-model-name qwen-2.5-coder-7b-instruct

export IDA_LLM_API_KEY=EMPTY      # whatever key your endpoint expects
python rerank.py --dataset apps --metadata_path data/apps_enriched_metadata.jsonl \
  --first_stage_results runs/retrieval/apps/jina-code/apps_metadata_plus_code_jinaai__jina-code-embeddings-0.5b_ranked_results.json \
  --mode code_only code_metadata code_metadata_tags \
  --llm_model qwen-2.5-coder-7b-instruct --tokenizer_name Qwen/Qwen2.5-Coder-7B-Instruct \
  --ida_base_url http://localhost:8000/v1 \
  --top_k_in 100 --top_k_out 100 --max_input_tokens 8192 --batch_size 100 \
  --results_dir runs/reranking/apps/jina-code/metadata_code
```

| Option | Default | Description |
|---|---|---|
| `--mode` | required | what the reranker sees: `code_only`, `code_metadata`, `code_metadata_tags` |
| `--first_stage_results` | required | a `*_ranked_results.json` written by `retrieve.py` |
| `--top_k_in` / `--top_k_out` | `100` / `100` | candidates scored / kept |
| `--max_input_tokens` | `8192` | prompt budget; the document is truncated to fit |
| `--batch_size` | `4` | parallel requests to the endpoint |
| `--top_logprobs` | `20` | log-probabilities searched for "yes" / "no" |
| `--llm_backend` | `ida` | `ida` (OpenAI-compatible endpoint) or `local_hf` (transformers) |
| `--max_queries` | `-1` | rerank only the first N queries, for testing |

### 4. Significance tests — `analysis/`

| Script | Compares | Output in `runs/analysis/` |
|---|---|---|
| `analysis/retrieval_significance.py` | first stage: Code vs. Code\|Desc, and Code vs. every representation | `retrieval_code_vs_desc.{md,csv}`, `retrieval_all_representations.csv` |
| `analysis/reranker_input_significance.py` | reranker input: Code vs. Code\|Desc vs. Code\|Desc\|Tags | `reranker_inputs.{md,csv}` |
| `analysis/first_stage_for_code_reranker.py` | a code-only reranker on Code, Code\|Desc or Code\|Desc\|Tags candidates | `code_reranker_by_first_stage.{md,csv}` |
| `analysis/annotation_cost.py` | LLM calls, tokens, annotation length, index size, timing | `annotation_cost.md` |

Paired t-tests over queries on per-query scores recomputed from the saved
rankings with `pytrec_eval`, Bonferroni-corrected within each family of
comparisons ([`analysis/significance_testing.py`](analysis/significance_testing.py)).
The scripts read `runs/`; set `RUNS_DIR=/path/to/runs` to use another location.

---

<a id="running-all-experiments"></a>

## Running all experiments

```bash
bash scripts/run_retrieval.sh    # 5 retrievers x 15 representations, both datasets
LLM_BASE_URL=http://localhost:8000/v1 \
bash scripts/run_reranking.sh    # LLM reranking of the top-100
bash scripts/run_analysis.sh     # significance tests and cost statistics
```

`run_reranking.sh` reranks, for every retriever and dataset:

| First stage | Reranker sees |
|---|---|
| Code\|Desc | Code · Code\|Desc · Code\|Desc\|Tags |
| Code | Code |
| Code\|Desc\|Tags | Code |

| Environment variable | Default | Used by |
|---|---|---|
| `DATASETS` | `apps synthetic-text2sql` | retrieval, reranking |
| `RETRIEVERS` | `e5-base bge-m3 jina-code coderankembed bm25` | retrieval, reranking |
| `BATCH_SIZE` | `32` | retrieval (encoding) |
| `LLM_MODEL` / `TOKENIZER` | `qwen-2.5-coder-7b-instruct` / `Qwen/Qwen2.5-Coder-7B-Instruct` | reranking |
| `LLM_BASE_URL` | – | reranking, annotation |
| `CONCURRENCY` | `100` | reranking (parallel requests) |
| `RUNS_DIR` | `runs` | all |

> ⏱️ BM25 takes minutes on a CPU; a dense retriever takes hours per dataset on
> one GPU (Synthetic-Text2SQL has 105K documents to encode per representation).
> One reranking run scores 376,500 (APPS) or 585,100 (Synthetic-Text2SQL)
> query–document pairs: about 1–4 h with a 7B model at 100 parallel requests.
> Run a subset with e.g. `DATASETS="apps" RETRIEVERS="bm25" bash scripts/run_retrieval.sh`.

### Output format

```
runs/retrieval/<dataset>/<retriever>/<dataset>_<mode>_<encoder>_{ranked_results,metrics}.json
runs/reranking/<dataset>/<retriever>/<first_stage>/<dataset>_<reranker_input>_..._{reranked_results,metrics}.json
```

`*_ranked_results.json` / `*_reranked_results.json` map each query id to
`{doc_id: score}`. `*_metrics.json` holds NDCG, MAP, Recall and Precision at
1–1000, plus timing and index-size measurements.

---

<a id="repository-structure"></a>

## Repository structure

```
├── generate_metadata.py      LLM annotation of the corpus
├── retrieve.py               first-stage retrieval (dense / BM25 / RRF)
├── rerank.py                 LLM pointwise reranking
├── scripts/
│   ├── run_retrieval.sh      every retriever x representation
│   ├── run_reranking.sh      every reranker setting
│   └── run_analysis.sh       significance tests and cost statistics
├── src/
│   ├── generation/           annotation generation
│   ├── retrievers/           dense, BM25, RRF; document text per representation
│   │   └── configs/retrieval_fields.yaml
│   ├── rerankers/            prompt building, field selection, pointwise scoring
│   ├── llms/                 OpenAI-compatible / local LLM client
│   ├── utils/
│   ├── runner.py
│   └── config.py
├── analysis/                 paired significance tests, cost statistics
├── prompts/                  annotation and reranking prompts   → prompts/README.md
├── data/                     annotations of both corpora        → data/README.md
└── requirements.txt
```

---

## Notes

- **Determinism.** Dense and BM25 retrieval are deterministic. Reranking uses
  greedy next-token log-probabilities and is deterministic up to server-side
  numerical noise.
- **Failed annotations** (APPS 10, Synthetic-Text2SQL 1,792 documents) are kept
  with a `generation_error` field; those documents are indexed by their code
  alone.

## Citation

```bibtex
@misc{semantic-enrichment-code-retrieval,
  title        = {Semantic Enrichment for Code Retrieval: Bridging Natural Language--Code Gap},
  howpublished = {\url{https://github.com/Susmitacse/Semantic-Enrichment-for-Code-Retrieval}}
}
```
