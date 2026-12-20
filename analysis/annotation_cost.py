"""
Annotation cost and efficiency: LLM calls, tokens, annotation length, index
size, corpus-encoding time and query latency, Code vs. Code|Desc.

Token counts re-tokenize the generation prompts (rebuilt with the same prompt
builder generate_metadata.py uses) and the saved annotations with the
annotation model's tokenizer; retries are not counted. Index size and timings
come from the "index_size" / "efficiency" blocks that retrieve.py writes into
each run's *_metrics.json.

Usage:
    python -m analysis.annotation_cost --tokenizer <hf-model-id>             # annotation statistics + runs
    python -m analysis.annotation_cost --tokenizer <hf-model-id> --no_runs   # annotation statistics only
    -> runs/analysis/annotation_cost.md
"""

import argparse
import json
import os
import statistics as st

from analysis.run_layout import DATASETS, RETRIEVERS, retrieval_run

METADATA_PATHS = {
    "apps": "data/apps_enriched_metadata.jsonl",
    "synthetic-text2sql": "data/synthetic-text2sql_enriched_metadata.jsonl",
}
TASK_TYPES = {"apps": "text_to_code", "synthetic-text2sql": "text_to_sql"}


def annotation_stats(dataset: str, tokenizer) -> dict:
    from src.generation.metadata_prompts import build_metadata_generation_prompt

    with open(METADATA_PATHS[dataset], encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    ok = [r for r in records if not (isinstance(r["metadata"], dict) and "generation_error" in r["metadata"])]

    def n_tokens(texts):
        return [len(ids) for ids in tokenizer(texts, add_special_tokens=False)["input_ids"]]

    prompts = n_tokens([build_metadata_generation_prompt(r["code"], task_type=TASK_TYPES[dataset],
                                                         dataset=dataset) for r in records])
    outputs = n_tokens([json.dumps(r["metadata"], ensure_ascii=False) for r in ok])
    code = n_tokens([r["code"] for r in ok])
    return {
        "calls": len(records), "failed": len(records) - len(ok),
        "prompt_total": sum(prompts), "prompt_mean": st.mean(prompts),
        "output_total": sum(outputs), "output_mean": st.mean(outputs),
        "code_mean": st.mean(code),
        "chars_mean": st.mean(len(json.dumps(r["metadata"], ensure_ascii=False)) for r in ok),
    }


def run_stats(dataset: str, retriever: str, mode: str):
    path = retrieval_run(dataset, retriever, mode, kind="metrics")
    if path is None:
        return None
    with open(path, encoding="utf-8") as f:
        m = json.load(f)
    e = m.get("efficiency", {})
    return {
        "encode_s": e.get("corpus_encode_seconds"),
        "index_s": e.get("index_build_seconds"),
        "query_ms": e.get("query_encoding_ms_per_query"),
        "search_ms": e.get("search_ms_per_query_avg"),
        "index_mb": m.get("index_size", {}).get("index_total_mb"),
    }


def fmt(v, nd=2):
    return "–" if v is None else f"{v:,.{nd}f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", default="runs/analysis/annotation_cost.md")
    parser.add_argument("--no_runs", action="store_true", help="skip the index-size / timing tables")
    parser.add_argument("--tokenizer", required=True,
                        help="tokenizer of the annotation model (Hugging Face id), used to count tokens")
    args = parser.parse_args()

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)

    lines = ["# Annotation cost and efficiency", "",
             f"Tokens counted with `{args.tokenizer}`.", "",
             "| | " + " | ".join(DATASETS) + " |", "|---|" + "---:|" * len(DATASETS)]
    stats = {ds: annotation_stats(ds, tokenizer) for ds in DATASETS}
    rows = [
        ("LLM calls (one per document)", lambda s: f"{s['calls']:,}"),
        ("Failed generations", lambda s: f"{s['failed']:,}"),
        ("Input tokens, total", lambda s: f"{s['prompt_total']:,}"),
        ("Input tokens per call", lambda s: f"{s['prompt_mean']:.0f}"),
        ("Output tokens, total", lambda s: f"{s['output_total']:,}"),
        ("Annotation length (tokens, mean)", lambda s: f"{s['output_mean']:.0f}"),
        ("Annotation length (characters, mean)", lambda s: f"{s['chars_mean']:.0f}"),
        ("Document length (tokens, mean)", lambda s: f"{s['code_mean']:.0f}"),
        ("Annotation / document length", lambda s: f"{s['output_mean'] / s['code_mean']:.1f}x"),
    ]
    for label, f in rows:
        lines.append(f"| {label} | " + " | ".join(f(stats[ds]) for ds in DATASETS) + " |")

    if not args.no_runs:
        lines += ["", "## Index size and timing: Code -> Code|Desc", "",
                  "From each run's *_metrics.json. Index size: the retriever's cached index files "
                  "(dense: embeddings + FAISS; BM25: bm25s index directory); – = not recorded for that run. "
                  "\"cached\" = the embeddings were reused from an earlier run, so no encoding time "
                  "was measured.", ""]
        for ds in DATASETS:
            lines += [f"### {ds}", "",
                      "| Retriever | Index (MB) | Corpus encoding (s) | Index build (s) | "
                      "Query encoding (ms/query) | Search (ms/query) |",
                      "|---|---|---|---|---|---|"]
            for retriever, label in RETRIEVERS:
                a, b = run_stats(ds, retriever, "code_only"), run_stats(ds, retriever, "metadata_plus_code")
                if a is None or b is None:
                    continue
                def show(run, k):
                    if k in ("encode_s", "query_ms") and retriever == "bm25":
                        return "n/a"     # BM25 has no encoder
                    if k == "encode_s" and run[k] == 0:
                        return "cached"  # embeddings were loaded from an earlier run
                    return fmt(run[k])
                cells = [f"{show(a, k)} → {show(b, k)}" for k in ("index_mb", "encode_s", "index_s",
                                                                 "query_ms", "search_ms")]
                lines.append(f"| {label} | " + " | ".join(cells) + " |")
            lines.append("")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\n[save] {args.out}")


if __name__ == "__main__":
    main()
