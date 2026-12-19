#!/usr/bin/env python3
"""
Representation-space visualization for metadata-enhanced code retrieval.

This script visualizes the embedding-space relationship between:

1. Queries and code documents
2. Queries, code documents, and metadata
3. Queries, code documents, metadata, and metadata+code

It does NOT use first-stage retrieval results.
It loads queries and corpus directly from COIR Hugging Face datasets.

Main purpose:
    Show whether generated metadata bridges the embedding-space gap between
    natural-language queries and source code documents.

Example:

python analysis/plot_umap.py \
  --dataset apps \
  --metadata_path data/text_to_code/apps_w_io/apps_enriched_metadata.jsonl \
  --model_name intfloat/e5-base-v2 \
  --projection umap \
  --max_queries 300 \
  --max_docs -1 \
  --output_dir analysis/plots/representation_space
"""

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from datasets import load_dataset
from sentence_transformers import SentenceTransformer


COIR_DATASETS = {
    "apps": "CoIR-Retrieval/apps-queries-corpus",
    "synthetic-text2sql": "CoIR-Retrieval/synthetic-text2sql-queries-corpus",
}


# ============================================================
# Basic utilities
# ============================================================

def normalize_id(x: Any) -> str:
    return str(x)


def first_key(row: Dict[str, Any], keys: List[str]) -> Optional[str]:
    for key in keys:
        if key in row and row[key] is not None:
            return key
    return None


def load_json_or_jsonl(path: str) -> Any:
    path = str(path)

    if path.endswith(".jsonl"):
        rows = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ============================================================
# COIR loading
# ============================================================

def parse_queries_and_corpus_from_rows(
    rows: List[Dict[str, Any]]
) -> Tuple[Dict[str, str], Dict[str, str]]:
    """
    Robust parser for COIR queries-corpus datasets.

    COIR stores queries and corpus in one dataset for some tasks.
    Usually:
        q* = query id
        c* = corpus/code doc id

    Returns:
        queries: {qid: query_text}
        corpus:  {docid: code_text}
    """
    queries: Dict[str, str] = {}
    corpus: Dict[str, str] = {}

    for row in rows:
        id_key = first_key(
            row,
            [
                "query_id",
                "qid",
                "doc_id",
                "docid",
                "corpus_id",
                "_id",
                "id",
                "code-idx",
                "code_idx",
                "cid",
            ],
        )

        if not id_key:
            continue

        item_id = normalize_id(row[id_key])

        # Query text keys
        query_text_key = first_key(
            row,
            [
                "query",
                "question",
                "problem_statement",
                "description",
                "nl",
            ],
        )

        # Corpus/code text keys
        code_text_key = first_key(
            row,
            [
                "code",
                "contents",
                "document",
                "body",
                "answer",
            ],
        )

        # Generic fallback
        generic_text_key = first_key(row, ["text"])

        # Prefer id prefix when available.
        if item_id.startswith("q"):
            text_key = query_text_key or generic_text_key
            if text_key:
                queries[item_id] = str(row[text_key])

        elif item_id.startswith("c"):
            text_key = code_text_key or generic_text_key
            if text_key:
                corpus[item_id] = str(row[text_key])

        else:
            # Fallback if ids do not use q/c prefix.
            if query_text_key:
                queries[item_id] = str(row[query_text_key])
            elif code_text_key:
                corpus[item_id] = str(row[code_text_key])
            elif generic_text_key:
                # If uncertain, treat generic text as corpus.
                corpus[item_id] = str(row[generic_text_key])

    return queries, corpus


def load_coir_queries_corpus(dataset_name: str) -> Tuple[Dict[str, str], Dict[str, str]]:
    repo = COIR_DATASETS[dataset_name]
    print(f"[load] COIR queries/corpus: {repo}")

    ds = load_dataset(repo)

    queries: Dict[str, str] = {}
    corpus: Dict[str, str] = {}

    for split_name, split_ds in ds.items():
        rows = [dict(x) for x in split_ds]
        q_part, c_part = parse_queries_and_corpus_from_rows(rows)

        print(
            f"[debug] split={split_name}, parsed queries={len(q_part)}, corpus={len(c_part)}"
        )

        queries.update(q_part)
        corpus.update(c_part)

    if not queries or not corpus:
        print("[debug] Could not parse correctly. Showing first few rows:")
        for split_name, split_ds in ds.items():
            print(f"[debug] split={split_name}")
            for i in range(min(5, len(split_ds))):
                print(dict(split_ds[i]))
            break

        raise RuntimeError(
            f"Could not parse queries/corpus from {repo}. "
            f"queries={len(queries)}, corpus={len(corpus)}"
        )

    print(f"[load] queries={len(queries)}, corpus={len(corpus)}")
    print(f"[debug] first query ids: {list(queries.keys())[:5]}")
    print(f"[debug] first corpus ids: {list(corpus.keys())[:5]}")

    return queries, corpus


# ============================================================
# Metadata loading
# ============================================================

def metadata_row_to_text(row: Dict[str, Any]) -> str:
    """
    Converts one metadata JSON object into one string.
    Handles flexible metadata field names.
    """
    parts: List[str] = []

    fields = [
        "metadata",
        "summary",
        "description",
        "functionality",
        "intent",
        "high_level_implementation",
        "implementation_details",
        "constraints",
        "input_output",
        "api_usage",
        "libraries",
        "tags",
        "semantic_tags",
        "keywords",
    ]

    for field in fields:
        if field not in row or row[field] in [None, ""]:
            continue

        value = row[field]

        if isinstance(value, dict):
            for k, v in value.items():
                if v not in [None, ""]:
                    parts.append(f"{k}: {v}")

        elif isinstance(value, list):
            parts.append(" ".join(map(str, value)))

        else:
            parts.append(str(value))

    return "\n".join(parts).strip()


def load_metadata(path: str) -> Dict[str, str]:
    data = load_json_or_jsonl(path)
    metadata: Dict[str, str] = {}

    if isinstance(data, dict):
        for docid, value in data.items():
            docid = normalize_id(docid)

            if isinstance(value, str):
                metadata[docid] = value
            elif isinstance(value, dict):
                metadata[docid] = metadata_row_to_text(value)

        print(f"[load] metadata={len(metadata)}")
        return metadata

    for row in data:
        if not isinstance(row, dict):
            continue

        doc_key = first_key(
            row,
            [
                "doc_id",
                "docid",
                "corpus_id",
                "_id",
                "id",
                "code-idx",
                "code_idx",
                "cid",
            ],
        )

        if doc_key:
            docid = normalize_id(row[doc_key])
            metadata[docid] = metadata_row_to_text(row)

    print(f"[load] metadata={len(metadata)}")
    return metadata


# ============================================================
# Embedding helpers
# ============================================================

def format_query(text: str, model_name: str) -> str:
    """
    E5 models expect query prefix.
    """
    if "e5" in model_name.lower():
        return f"query: {text}"
    return text


def format_passage(text: str, model_name: str) -> str:
    """
    E5 models expect passage prefix.
    """
    if "e5" in model_name.lower():
        return f"passage: {text}"
    return text


def encode_texts(
    model: SentenceTransformer,
    texts: List[str],
    batch_size: int,
    label: str,
) -> np.ndarray:
    print(f"[embed] {label}: {len(texts)} texts")

    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    return embeddings


# ============================================================
# Projection
# ============================================================

def project_embeddings(x: np.ndarray, method: str, seed: int) -> np.ndarray:
    if method == "pca":
        from sklearn.decomposition import PCA

        return PCA(n_components=2, random_state=seed).fit_transform(x)

    if method == "umap":
        try:
            import umap
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "UMAP is not installed. Install it with: python -m pip install umap-learn"
            ) from exc

        return umap.UMAP(
            n_components=2,
            n_neighbors=20,
            min_dist=0.1,
            metric="cosine",
            random_state=seed,
        ).fit_transform(x)

    if method == "tsne":
        from sklearn.manifold import TSNE

        perplexity = min(30, max(5, (len(x) - 1) // 3))

        return TSNE(
            n_components=2,
            perplexity=perplexity,
            init="pca",
            learning_rate="auto",
            random_state=seed,
        ).fit_transform(x)

    raise ValueError(f"Unknown projection method: {method}")


# ============================================================
# Plotting
# ============================================================

def plot_groups(
    df: pd.DataFrame,
    output_path: Path,
    title: str,
    alpha: float = 0.18,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 6.5))

    markers = {
        "Query": "*",
        "Code": "o",
        "Metadata": "^",
        "Metadata+Code": "s",
    }

    sizes = {
        "Query": 55,
        "Code": 5,
        "Metadata": 5,
        "Metadata+Code": 5,
    }

    # plot in this order so query appears on top
    order = ["Code", "Metadata", "Metadata+Code", "Query"]

    for group in order:
        if group not in set(df["group"]):
            continue

        g = df[df["group"] == group]

        ax.scatter(
            g["x"],
            g["y"],
            s=sizes.get(group, 5),
            marker=markers.get(group, "o"),
            alpha=0.90 if group == "Query" else alpha,
            label=group,
        )

    ax.set_title(title)
    ax.set_xlabel("Projection dimension 1")
    ax.set_ylabel("Projection dimension 2")
    ax.grid(alpha=0.20)
    ax.legend(frameon=False, fontsize=9, markerscale=2)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_projection(
    groups: Dict[str, np.ndarray],
    output_path: Path,
    title: str,
    seed: int,
    method: str,
) -> None:
    all_embs = []
    labels = []

    for group_name, emb in groups.items():
        all_embs.append(emb)
        labels.extend([group_name] * len(emb))

    all_embs = np.vstack(all_embs)

    print(f"[project] {title}")
    print(f"[project] total points={len(labels)}, method={method}")

    coords = project_embeddings(all_embs, method=method, seed=seed)

    rows = []
    for i, label in enumerate(labels):
        rows.append(
            {
                "group": label,
                "x": coords[i, 0],
                "y": coords[i, 1],
            }
        )

    df = pd.DataFrame(rows)

    csv_path = output_path.with_suffix(".csv")
    df.to_csv(csv_path, index=False)

    plot_groups(df, output_path, title)

    print(f"[saved] plot: {output_path}")
    print(f"[saved] coords: {csv_path}")


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        required=True,
        choices=["apps", "synthetic-text2sql"],
    )

    parser.add_argument(
        "--metadata_path",
        required=True,
        help="Path to generated metadata JSON/JSONL file.",
    )

    parser.add_argument(
        "--model_name",
        default="intfloat/e5-base-v2",
        help="Embedding model name.",
    )

    parser.add_argument(
        "--max_queries",
        type=int,
        default=300,
        help="Number of queries to show. Use -1 for all queries.",
    )

    parser.add_argument(
        "--max_docs",
        type=int,
        default=-1,
        help="Number of corpus docs to show. Use -1 for all docs.",
    )

    parser.add_argument(
        "--projection",
        choices=["umap", "pca", "tsne"],
        default="umap",
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=32,
    )

    parser.add_argument(
        "--output_dir",
        default="analysis/plots/representation_space",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    queries, corpus = load_coir_queries_corpus(args.dataset)
    metadata = load_metadata(args.metadata_path)

    # Keep only documents that have metadata.
    doc_ids = [
        docid
        for docid in corpus.keys()
        if docid in metadata and metadata[docid].strip()
    ]

    if not doc_ids:
        raise RuntimeError(
            "No overlap between COIR corpus document IDs and metadata document IDs."
        )

    query_ids = list(queries.keys())

    # Sample queries, but map all docs by default.
    if args.max_queries is not None and args.max_queries > 0:
        query_ids = random.sample(query_ids, min(args.max_queries, len(query_ids)))

    if args.max_docs is not None and args.max_docs > 0:
        doc_ids = random.sample(doc_ids, min(args.max_docs, len(doc_ids)))

    print(f"[sample] queries plotted={len(query_ids)}")
    print(f"[sample] docs plotted={len(doc_ids)}")

    query_texts = [
        format_query(queries[qid], args.model_name)
        for qid in query_ids
    ]

    code_texts = [
        format_passage(corpus[docid], args.model_name)
        for docid in doc_ids
    ]

    metadata_texts = [
        format_passage(metadata[docid], args.model_name)
        for docid in doc_ids
    ]

    metadata_code_texts = [
        format_passage(
            f"{metadata[docid]}\n\nCode:\n{corpus[docid]}",
            args.model_name,
        )
        for docid in doc_ids
    ]

    model = SentenceTransformer(args.model_name)

    query_emb = encode_texts(
        model=model,
        texts=query_texts,
        batch_size=args.batch_size,
        label="queries",
    )

    code_emb = encode_texts(
        model=model,
        texts=code_texts,
        batch_size=args.batch_size,
        label="code documents",
    )

    metadata_emb = encode_texts(
        model=model,
        texts=metadata_texts,
        batch_size=args.batch_size,
        label="metadata documents",
    )

    metadata_code_emb = encode_texts(
        model=model,
        texts=metadata_code_texts,
        batch_size=args.batch_size,
        label="metadata+code documents",
    )

    out_dir = Path(args.output_dir) / args.dataset
    out_dir.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # Plot 1: Query vs Code
    # --------------------------------------------------------
    save_projection(
        groups={
            "Query": query_emb,
            "Code": code_emb,
        },
        output_path=out_dir / f"{args.dataset}_01_query_code_gap_{args.projection}.png",
        title=f"{args.dataset}: Query and code embedding space",
        seed=args.seed,
        method=args.projection,
    )

    # --------------------------------------------------------
    # Plot 2: Query vs Code vs Metadata
    # --------------------------------------------------------
    save_projection(
        groups={
            "Query": query_emb,
            "Code": code_emb,
            "Metadata": metadata_emb,
        },
        output_path=out_dir / f"{args.dataset}_02_query_code_metadata_{args.projection}.png",
        title=f"{args.dataset}: Query, code, and metadata embedding space",
        seed=args.seed,
        method=args.projection,
    )

    # --------------------------------------------------------
    # Plot 3: Query vs Code vs Metadata vs Metadata+Code
    # --------------------------------------------------------
    save_projection(
        groups={
            "Query": query_emb,
            "Code": code_emb,
            "Metadata": metadata_emb,
            "Metadata+Code": metadata_code_emb,
        },
        output_path=out_dir / f"{args.dataset}_03_query_code_metadata_metacode_{args.projection}.png",
        title=f"{args.dataset}: Query, code, metadata, and metadata+code embedding space",
        seed=args.seed,
        method=args.projection,
    )

    print("[done]")


if __name__ == "__main__":
    main()