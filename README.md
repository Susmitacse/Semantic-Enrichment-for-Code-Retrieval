<div align="center">

# Semantic Enrichment for Code Retrieval
### Bridging the Natural Language–Code Gap

Code, prompts, LLM annotations and results for the ECIR 2027 paper

[Quick start](#quick-start) •
[Reproduce the paper](#reproduce-the-paper) •
[Repository layout](#repository-layout) •
[Results](RESULTS.md)

</div>

---

## 💡 The idea

Natural-language queries and source code use different vocabularies. We ask an
LLM to describe every corpus document **once, offline**: what it does, how it
works, its input/output (or the tables it uses), and a few tags. We then use
that annotation in both retrieval stages:

```
                  ┌─────────────────────────────┐
  corpus code ───▶│ 1. Annotate                 │───▶ Code | Description | Tags
                  │    Qwen2.5-Coder-14B,       │
                  │    one call per document    │
                  └─────────────────────────────┘
                                 │
        query ───────────────────┼─────────────────────────────┐
                                 ▼                             ▼
                  ┌─────────────────────────────┐  ┌─────────────────────────────┐
                  │ 2. First-stage retrieval    │  │ 3. Rerank the top-100       │
                  │    E5 · BGE-M3 · Jina-Code  │─▶│    Qwen2.5-Coder-7B, yes/no │───▶ ranking
                  │    CodeRankEmbed · BM25     │  │    P(yes) / (P(yes)+P(no))  │
                  │    over Code or Code|Desc   │  │    sees Code or Code|Desc|T │
                  └─────────────────────────────┘  └─────────────────────────────┘
```

Datasets (from [CoIR](https://github.com/CoIR-team/coir)): **APPS** (8,765
documents, 3,765 test queries) and **Synthetic-Text2SQL** (105,851 documents,
5,851 test queries). They are downloaded from Hugging Face automatically.

**Notation:** C = code · D = description · T = tags · DC / DTC = description
(+ tags) + code · WC / IOC / QC / DBC / OTC = one description field + code ·
RRF = rank fusion of the C and D rankings.

---

<a id="quick-start"></a>

## 🚀 Quick start

**1. Clone and install** (Python 3.10+; a GPU is needed only for the dense retrievers)

```bash
git clone https://github.com/Susmitacse/Semantic-Enrichment-for-Code-Retrieval.git
cd Semantic-Enrichment-for-Code-Retrieval

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

**2. Unpack the annotations** (the exact ones used in the paper)

```bash
gunzip -k data/*.jsonl.gz
# -> data/apps_enriched_metadata.jsonl                (8,765 records)
# -> data/synthetic-text2sql_enriched_metadata.jsonl  (105,851 records)
```

**3. Try one run** (BM25 on a CPU, a couple of minutes)

```bash
python retrieve.py --dataset apps \
  --metadata_path data/apps_enriched_metadata.jsonl \
  --retriever sparse --representation code metadata_code \
  --results_dir runs/retrieval/apps/bm25
```

Expected NDCG@10: **0.010** with the code only and **0.142** with the
description added: the BM25 row of Table 2.

---

<a id="reproduce-the-paper"></a>

## 📊 Reproduce the paper

| Paper | What it shows | Script | Output |
|---|---|---|---|
| Table 2 | Code vs. Code\|Desc first-stage retrieval | `analysis/retrieval_significance.py` | `analysis/results/table2_retrieval.{md,csv}` |
| Fig. 2 | Retrieval and reranking: code vs. description pipeline | `analysis/plot_fig2_stage_bars.py` | `analysis/figures/fig2_<dataset>_stage_bars.{pdf,png}` |
| Fig. 3 | Every representation × retriever (nDCG@10, R@100) | `analysis/plot_fig3_heatmap.py` | `analysis/figures/fig3_<dataset>_ndcg_cut_10_recall_100.{pdf,png}` |
| Table 3 | What the reranker sees (C vs. DC vs. DTC) | `analysis/table3_reranker_inputs.py` | `analysis/results/table3_reranker_inputs.{md,csv}` |
| Table 4 | A code-only reranker on different first stages | `analysis/table4_code_only_reranking.py` | `analysis/results/table4_code_only_reranking.{md,csv}` |
| Efficiency | Calls, tokens, annotation length, index size, timing | `analysis/annotation_cost.py` | `analysis/results/annotation_cost.md` |

The committed `analysis/results/` and `analysis/figures/` are the outputs
behind the paper, so they can be inspected without running anything.

### Step 1: first-stage retrieval (Table 2, Figs. 2–3)

```bash
bash scripts/run_retrieval.sh
```

This runs the 5 retrievers × 15 representations (C, D, DT, DC, DTC, 4
field-only, 4 field + code, 2 RRF) on both datasets into `runs/retrieval/`.
The encoders are fetched from Hugging Face: `intfloat/e5-base-v2`,
`BAAI/bge-m3`, `jinaai/jina-code-embeddings-0.5b`, `nomic-ai/CodeRankEmbed`.

> ⏱️ BM25 takes minutes on a CPU; a dense retriever takes hours per dataset on
> one GPU (Text2SQL has 105K documents to encode for each representation).
> Run a subset with
> `DATASETS="apps" RETRIEVERS="bm25 e5-base" bash scripts/run_retrieval.sh`.
> `BATCH_SIZE=64` speeds up encoding on a large GPU.

### Step 2: LLM reranking (Tables 3–4, Fig. 2)

The reranker is called through an **OpenAI-compatible completions endpoint**
that returns token log-probabilities, for example a [vLLM](https://docs.vllm.ai) server:

```bash
# on a GPU machine
vllm serve Qwen/Qwen2.5-Coder-7B-Instruct --served-model-name qwen-2.5-coder-7b-instruct

export IDA_LLM_API_KEY=EMPTY      # whatever key your endpoint expects
LLM_BASE_URL=http://localhost:8000/v1 bash scripts/run_reranking.sh
```

For every retriever and dataset this reranks the top-100 of:

| First stage | Reranker sees | Used in |
|---|---|---|
| Code\|Desc | Code · Code\|Desc · Code\|Desc\|Tags | Table 3, Table 4, Fig. 2 |
| Code | Code | Table 4, Fig. 2 |
| Code\|Desc\|Tags | Code | Table 4 |

> ⏱️ One run scores 376,500 (APPS) or 585,100 (Text2SQL) query–document pairs:
> about 1–4 h with the 7B model at 100 parallel requests. `CONCURRENCY`,
> `DATASETS` and `RETRIEVERS` control the load; `LLM_MODEL` and `TOKENIZER`
> select another reranker.

### Step 3: tables, tests and figures (CPU, a few minutes)

```bash
bash scripts/reproduce_paper.sh
```

Significance is a paired t-test over queries, Bonferroni-corrected within each
family (Table 2: 3 metrics; Fig. 3: 14 representations × 3 metrics per
retriever; Tables 3–4: 2 comparisons). Per-query scores are recomputed from the
saved rankings with `pytrec_eval`.

### Optional: regenerate the annotations

The shipped annotations make this unnecessary. To create them again with
Qwen2.5-Coder-14B-Instruct behind an OpenAI-compatible endpoint:

```bash
export IDA_LLM_API_KEY=...                    # endpoint key
export LLM_BASE_URL=http://localhost:8000/v1
python generate_metadata.py --dataset apps \
  --gen_model qwen-2.5-coder-14b-instruct --output_dir data \
  --max_input_chars -1 --max_new_tokens 500
```

Generation is resumable (finished documents are skipped) and also works with a
local model (`--llm_backend local_hf --gen_model Qwen/Qwen2.5-Coder-14B-Instruct`).
Another server or model version will give slightly different annotations.

---

<a id="repository-layout"></a>

## 🗂️ Repository layout

```
├── retrieve.py               first-stage retrieval (dense / BM25 / RRF)
├── rerank.py                 LLM pointwise reranking
├── generate_metadata.py      LLM annotation of the corpus
├── scripts/
│   ├── run_retrieval.sh      every first-stage run in the paper
│   ├── run_reranking.sh      every reranking run in the paper
│   └── reproduce_paper.sh    tables, significance tests, figures
├── prompts/                  annotation and reranking prompts    → prompts/README.md
├── data/                     the annotations used in the paper   → data/README.md
├── src/
│   ├── generation/           annotation generation
│   ├── retrievers/           dense, BM25, RRF; document text per representation
│   │   └── configs/retrieval_fields.yaml   annotation fields that form D, T and the field groups
│   ├── rerankers/            prompt building, field selection, pointwise scoring
│   ├── llms/                 OpenAI-compatible / local LLM client
│   └── runner.py, config.py, utils/
├── analysis/                 paper tables and figures
│   ├── results/              Tables 2–4 and the Fig. 3 data (committed)
│   └── figures/              Figs. 2–3 (committed)
├── RESULTS.md                headline numbers and the cost / efficiency report
└── requirements.txt
```

Runs are written to `runs/` (git-ignored), one folder per setting:

```
runs/retrieval/<dataset>/<retriever>/<dataset>_<mode>_<encoder>_{ranked_results,metrics}.json
runs/reranking/<dataset>/<retriever>/<first_stage>/<dataset>_<reranker_input>_..._{reranked_results,metrics}.json
```

Each `*_metrics.json` holds NDCG / MAP / Recall / Precision at 1–1000 plus
timing and index-size measurements. The analysis scripts read `runs/`; set
`RUNS_DIR=/path/to/runs` to use another copy.

---

## 📝 Notes

- **Annotation cost and efficiency** (LLM calls, tokens, annotation length,
  index size, encoding time, query latency) are reported in
  [RESULTS.md](RESULTS.md#3-annotation-cost-and-efficiency).
- **Exactness.** Rerunning retrieval reproduces the committed numbers, except
  the BM25 RRF runs, which differ by at most 0.001 (APPS: 0.0954 vs. 0.0958)
  because they were produced with an earlier version of the fusion code.
  Reranking uses greedy next-token log-probabilities and is deterministic up to
  server-side numerical noise.
- **Failed annotations** (APPS 10, Text2SQL 1,792 documents) are kept with a
  `generation_error` field; those documents are indexed by their code alone.

## 📖 Citation

```bibtex
@inproceedings{semantic-enrichment-code-retrieval-2027,
  title     = {Semantic Enrichment for Code Retrieval: Bridging Natural Language--Code Gap},
  booktitle = {Advances in Information Retrieval: 49th European Conference on IR Research (ECIR 2027)},
  year      = {2027}
}
```
