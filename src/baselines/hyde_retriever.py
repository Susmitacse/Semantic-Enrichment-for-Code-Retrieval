"""
HyDE (Hypothetical Document Embeddings) retriever.

For each query, looks up a pre-generated hypothetical code/SQL document (see
src/generation/hyde_runner.py / generate_hyde.py) and searches for it against
the existing code_only corpus index -- as a document, not as a query.

backend="dense" (default): embeds the hypothetical document with DOCUMENT-style
formatting (e.g. e5's "passage:" prefix) and searches the dense code_only index.

backend="bm25": tokenizes the hypothetical document as a BM25 query and
searches the sparse code_only index (lexical HyDE -- the "pseudo-query" is a
plausible code solution's tokens instead of the raw natural-language query's
tokens).

Either way this composes the existing TimedDenseRetriever/TimedBM25Retriever
configured for retrieval_mode="code_only" for the document side, reusing their
caching/index-build/search logic exactly as plain code_only retrieval already
does, rather than duplicating it. Only query-side resolution is overridden:
hypothetical documents are used in place of the raw query.

No LLM calls happen during retrieval -- hypothetical documents must already be
cached by generate_hyde.py. Queries missing from the cache fall back to the raw
query text (flagged via timing["missing_hyde_count"]) so a run never crashes,
but this should be rare/zero once generation has completed for a dataset.
"""

import json
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import bm25s  # type: ignore
except Exception:
    bm25s = None

from coir.beir.retrieval.search.base import BaseSearch

from src.config import DEFAULT_EMBED_MODEL
from src.retrievers.dense_retriever import TimedDenseRetriever
from src.retrievers.bm25_retriever import TimedBM25Retriever
from src.utils.system_utils import get_system_snapshot
from src.utils.timing import elapsed, now


def load_hyde_map(path: str) -> Dict[str, str]:
    """query_id -> hypothetical_code, from a generate_hyde.py output JSONL."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"HyDE cache not found: {path}\n"
            f"Run generate_hyde.py for this dataset first."
        )

    hyde_map: Dict[str, str] = {}

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue

            obj = json.loads(line)
            qid = obj.get("query_id")
            hyp = obj.get("hypothetical_code", "")

            if qid is not None:
                hyde_map[str(qid)] = hyp

    return hyde_map


class TimedHyDERetriever(BaseSearch):
    def __init__(
        self,
        dataset: str,
        metadata_path: str,
        embed_model: str = DEFAULT_EMBED_MODEL,
        cache_dir: str = "cache",
        batch_size: int = 32,
        use_faiss: bool = True,
        measure_query_times: bool = True,
        hyde_cache_path: Optional[str] = None,
        hyde_cache_dir: str = "data/generated/hyde",
        retrieval_fields_path: str = "src/retrievers/configs/retrieval_fields.yaml",
        debug_fields: bool = False,
        debug_num_examples: int = 3,
        backend: str = "dense",
        bm25_k1: float = 1.5,
        bm25_b: float = 0.75,
    ) -> None:
        if backend not in ("dense", "bm25"):
            raise ValueError("TimedHyDERetriever backend must be 'dense' or 'bm25'.")

        if backend == "bm25" and bm25s is None:
            raise ImportError("bm25s is not installed. Install it with: pip install bm25s")

        self.dataset = dataset
        self.batch_size = batch_size
        self.measure_query_times = measure_query_times
        self.debug_fields = debug_fields
        self.debug_num_examples = debug_num_examples
        self.backend = backend

        self.hyde_cache_path = hyde_cache_path or os.path.join(
            hyde_cache_dir, f"{dataset}_hyde.jsonl"
        )
        self.hyde_map = load_hyde_map(self.hyde_cache_path)

        # Document side is exactly code_only retrieval (dense or bm25) -- reuse
        # it verbatim (cached embeddings/FAISS index or bm25s index) instead of
        # duplicating index logic.
        if backend == "dense":
            self.doc_retriever = TimedDenseRetriever(
                dataset=dataset,
                metadata_path=metadata_path,
                embed_model=embed_model,
                cache_dir=cache_dir,
                batch_size=batch_size,
                use_faiss=use_faiss,
                measure_query_times=measure_query_times,
                retrieval_mode="code_only",
                retrieval_fields_path=retrieval_fields_path,
                debug_fields=debug_fields,
                debug_num_examples=debug_num_examples,
            )
        else:
            self.doc_retriever = TimedBM25Retriever(
                dataset=dataset,
                metadata_path=metadata_path,
                retrieval_mode="code_only",
                k1=bm25_k1,
                b=bm25_b,
                measure_query_times=measure_query_times,
                retrieval_fields_path=retrieval_fields_path,
                debug_fields=debug_fields,
                debug_num_examples=debug_num_examples,
                cache_dir=cache_dir,
            )

        self.timing: Dict[str, Any] = {
            "retriever": "hyde",
            "backend": backend,
            "retrieval_mode": f"hyde_code_only_{backend}" if backend == "bm25" else "hyde_code_only",
            "target_corpus_mode": "code_only",
            "hyde_cache_path": self.hyde_cache_path,
            "hyde_query_count_cached": len(self.hyde_map),
            "missing_hyde_count": 0,
            "empty_hyde_count": 0,
            "hyde_query_encode_seconds": 0.0,
            "system_snapshots": {},
        }

    def search(
        self,
        corpus: Dict[str, Dict[str, str]],
        queries: Dict[str, str],
        top_k: int,
        score_function: Optional[str] = None,
        **kwargs: Any,
    ) -> Dict[str, Dict[str, float]]:
        # Builds/loads the cached code_only corpus index exactly as plain
        # code_only retrieval (dense or bm25) already does.
        self.doc_retriever._load_or_build_index(corpus)

        query_ids = list(queries.keys())
        hyde_texts, missing_count, empty_count = self._resolve_hyde_texts(queries)

        if self.debug_fields:
            for idx, qid in enumerate(query_ids[: self.debug_num_examples]):
                print("\n" + "=" * 80)
                print(f"[debug] HyDE HYPOTHETICAL DOCUMENT SENT TO {self.backend.upper()} SEARCH")
                print(f"[debug] query_id: {qid}")
                print(hyde_texts[idx][:2000])
                print("=" * 80)

        self.timing["missing_hyde_count"] = missing_count
        self.timing["empty_hyde_count"] = empty_count
        print(f"[hyde] missing_hyde_count: {missing_count} (fell back to raw query text)")
        print(f"[hyde] empty_hyde_count: {empty_count} (empty generation, used placeholder)")

        if self.backend == "dense":
            results = self._search_dense(query_ids, hyde_texts, top_k)
        else:
            results = self._search_bm25(query_ids, hyde_texts, top_k)

        self.timing["candidate_count"] = self.doc_retriever.timing.get("candidate_count", 0)
        self.timing["model_load_seconds"] = self.doc_retriever.timing.get("model_load_seconds", 0.0)
        self.timing["corpus_prepare_seconds"] = self.doc_retriever.timing.get("corpus_prepare_seconds", 0.0)
        self.timing["corpus_encode_seconds"] = self.doc_retriever.timing.get("corpus_encode_seconds", 0.0)
        self.timing["index_build_seconds"] = self.doc_retriever.timing.get("index_build_seconds", 0.0)
        self.timing["query_encode_seconds"] = self.timing["hyde_query_encode_seconds"]
        self.timing["system_snapshots"]["after_search"] = get_system_snapshot()

        return results

    def _search_dense(
        self,
        query_ids: List[str],
        hyde_texts: List[str],
        top_k: int,
    ) -> Dict[str, Dict[str, float]]:
        assert self.doc_retriever.doc_embeddings is not None

        t0 = now()
        # Document-style formatting/encoding: a hypothetical document is
        # embedded the same way a real corpus document would be, not as a query.
        encoder_texts = [
            self.doc_retriever._format_document_for_encoder(
                self.doc_retriever._sanitize_text(text, placeholder="empty hypothetical code")
            )
            for text in hyde_texts
        ]
        query_embeddings = self.doc_retriever.model.encode(
            encoder_texts,
            batch_size=self.batch_size,
            show_progress_bar=True,
            normalize_embeddings=True,
        )
        query_embeddings = np.asarray(query_embeddings, dtype="float32")
        self.timing["hyde_query_encode_seconds"] = elapsed(t0)

        if self.doc_retriever.use_faiss and self.doc_retriever.index is not None:
            results = self.doc_retriever._search_faiss(query_ids, query_embeddings, top_k)
        else:
            results = self.doc_retriever._search_numpy(query_ids, query_embeddings, top_k)

        self.timing["faiss_enabled"] = self.doc_retriever.timing.get("faiss_enabled", False)
        self.timing["search_seconds_total"] = self.doc_retriever.timing.get("search_seconds_total", 0.0)
        self.timing["search_seconds_per_query"] = self.doc_retriever.timing.get("search_seconds_per_query", [])

        return results

    def _search_bm25(
        self,
        query_ids: List[str],
        hyde_texts: List[str],
        top_k: int,
    ) -> Dict[str, Dict[str, float]]:
        # Lexical HyDE: the hypothetical code's tokens become the BM25 query,
        # in place of the raw natural-language query's tokens.
        safe_texts = [text if text.strip() else "empty hypothetical code" for text in hyde_texts]

        results: Dict[str, Dict[str, float]] = {}
        q_times: List[float] = []

        t_encode_start = now()

        for qid, text in zip(query_ids, safe_texts):
            t0 = now()
            query_tokens = bm25s.tokenize(text)
            docs, scores = self.doc_retriever.bm25.retrieve(
                query_tokens,
                corpus=self.doc_retriever.doc_ids,
                k=top_k,
            )
            q_times.append(elapsed(t0))
            results[qid] = self.doc_retriever._format_single_query_results(docs, scores)

        self.timing["hyde_query_encode_seconds"] = elapsed(t_encode_start)
        self.timing["faiss_enabled"] = False
        self.timing["search_seconds_total"] = float(sum(q_times))
        self.timing["search_seconds_per_query"] = q_times

        return results

    def _resolve_hyde_texts(self, queries: Dict[str, str]) -> Tuple[List[str], int, int]:
        texts: List[str] = []
        missing_count = 0
        empty_count = 0

        for qid, qtext in queries.items():
            hyp = self.hyde_map.get(str(qid))

            if hyp is None:
                missing_count += 1
                hyp = qtext
            elif not hyp.strip():
                empty_count += 1
                hyp = qtext

            texts.append(hyp)

        return texts, missing_count, empty_count
