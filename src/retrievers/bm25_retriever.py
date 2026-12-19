import hashlib
import json
import os
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from coir.beir.retrieval.search.base import BaseSearch

try:
    import bm25s  # type: ignore
except Exception as e:  # pragma: no cover
    bm25s = None
    BM25S_IMPORT_ERROR = e
else:
    BM25S_IMPORT_ERROR = None

from src.retrievers.text_builder import (
    build_document_text,
    get_field_labels_for_mode,
    get_retrieval_field_debug,
    load_retrieval_field_config,
)
from src.utils.io_utils import ensure_dir, load_metadata_jsonl
from src.utils.timing import elapsed, now


class TimedBM25Retriever(BaseSearch):
    """
    Fast sparse BM25 retriever using bm25s.

    This replaces the previous custom Python posting-list BM25 implementation.
    bm25s eagerly computes BM25 scores into sparse matrices, so query-time
    retrieval is much faster than manually looping through posting lists.

    Supported retrieval modes are the same as dense retrieval:
    - metadata_only
    - metadata_only_with_tags
    - metadata_plus_code
    - metadata_plus_code_with_tags
    - code_only

    Notes:
    - The bm25s index is saved to cache_dir and reused on later runs.
    - The cache key includes dataset, retrieval mode, selected fields, corpus ids,
      metadata path, and metadata file timestamp/size.
    - RRF is implemented separately in rrf_retriever.py.
    """

    def __init__(
        self,
        dataset: str,
        metadata_path: str,
        retrieval_mode: str = "metadata_only",
        k1: float = 1.5,
        b: float = 0.75,
        measure_query_times: bool = True,
        retrieval_fields_path: str = "src/retrievers/configs/retrieval_fields.yaml",
        debug_fields: bool = True,
        debug_num_examples: int = 3,
        cache_dir: str = "cache",
        bm25_method: str = "lucene",
        mmap: bool = False,
        stopwords: Optional[Union[str, List[str]]] = None,
    ) -> None:
        if bm25s is None:
            raise ImportError(
                "bm25s is not installed. Install it with: pip install bm25s"
            ) from BM25S_IMPORT_ERROR

        self.dataset = dataset
        self.metadata_path = metadata_path
        self.retrieval_mode = retrieval_mode
        self.k1 = k1
        self.b = b
        self.measure_query_times = measure_query_times
        self.retrieval_fields_path = retrieval_fields_path
        self.debug_fields = debug_fields
        self.debug_num_examples = debug_num_examples
        self.cache_dir = cache_dir
        self.bm25_method = bm25_method
        self.mmap = mmap
        self.stopwords = stopwords

        ensure_dir(self.cache_dir)

        self.retrieval_field_config = load_retrieval_field_config(self.retrieval_fields_path)
        self.field_labels, self.mode_field_debug = get_field_labels_for_mode(
            retrieval_field_config=self.retrieval_field_config,
            dataset=self.dataset,
            retrieval_mode=self.retrieval_mode,
        )

        t0 = now()
        self.metadata_map = load_metadata_jsonl(self.metadata_path)
        self.metadata_load_seconds = elapsed(t0)

        self.doc_ids: List[str] = []
        self.bm25 = None
        self.index_built = False
        self.index_dir: Optional[str] = None

        self.timing: Dict[str, Any] = {
            "retriever": "bm25s",
            "retrieval_mode": self.retrieval_mode,
            "retrieval_fields_path": self.retrieval_fields_path,
            "metadata_fields": self.mode_field_debug.get("metadata_fields", []),
            "tag_fields": self.mode_field_debug.get("tag_fields", []),
            "excluded_metadata_fields": self.mode_field_debug.get("excluded_metadata_fields", []),
            "excluded_tag_fields": self.mode_field_debug.get("excluded_tag_fields", []),
            "bm25_method": self.bm25_method,
            "k1": self.k1,
            "b": self.b,
            "mmap": self.mmap,
            "metadata_load_seconds": round(self.metadata_load_seconds, 4),
            "corpus_prepare_seconds": 0.0,
            "corpus_tokenize_seconds": 0.0,
            "index_build_seconds": 0.0,
            "index_load_seconds": 0.0,
            "query_tokenize_seconds": 0.0,
            "search_seconds_total": 0.0,
            "search_seconds_per_query": [],
            "candidate_count": 0,
            "cache_hit": False,
            "cache_path": "",
            "faiss_enabled": False,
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
        self._load_or_build_index(corpus)

        query_ids = list(queries.keys())
        query_texts = [queries[qid] for qid in query_ids]

        if self.measure_query_times:
            results: Dict[str, Dict[str, float]] = {}
            q_times: List[float] = []
            q_tokenize_total = 0.0

            for qid, qtext in zip(query_ids, query_texts):
                t_tok = now()
                query_tokens = bm25s.tokenize(qtext, stopwords=self.stopwords)
                q_tokenize_total += elapsed(t_tok)

                t0 = now()
                docs, scores = self.bm25.retrieve(
                    query_tokens,
                    corpus=self.doc_ids,
                    k=top_k,
                )
                q_times.append(elapsed(t0))
                results[qid] = self._format_single_query_results(docs, scores)

            self.timing["query_tokenize_seconds"] = q_tokenize_total
            self.timing["search_seconds_total"] = float(sum(q_times))
            self.timing["search_seconds_per_query"] = q_times
            return results

        t_tok = now()
        query_tokens = bm25s.tokenize(query_texts, stopwords=self.stopwords)
        self.timing["query_tokenize_seconds"] = elapsed(t_tok)

        t0 = now()
        docs, scores = self.bm25.retrieve(
            query_tokens,
            corpus=self.doc_ids,
            k=top_k,
        )
        self.timing["search_seconds_total"] = elapsed(t0)

        return self._format_batch_results(query_ids, docs, scores)

    def _load_or_build_index(self, corpus: Dict[str, Dict[str, str]]) -> None:
        if self.index_built:
            return

        self.timing["candidate_count"] = len(corpus)
        self.index_dir = self._build_cache_dir(corpus)
        self.timing["cache_path"] = self.index_dir

        if self.debug_fields:
            self._print_retrieval_field_debug(corpus, self.debug_num_examples)

        if self._cache_exists(self.index_dir):
            self._load_cached_index(self.index_dir)
        else:
            self._build_index(corpus, self.index_dir)

        self.index_built = True

    def _build_cache_dir(self, corpus: Dict[str, Dict[str, str]]) -> str:
        meta_stat = {}
        if os.path.exists(self.metadata_path):
            stat = os.stat(self.metadata_path)
            meta_stat = {
                "metadata_size": stat.st_size,
                "metadata_mtime": int(stat.st_mtime),
            }

        payload = {
            "dataset": self.dataset,
            "retrieval_mode": self.retrieval_mode,
            "field_labels": self.field_labels,
            "bm25_method": self.bm25_method,
            "k1": self.k1,
            "b": self.b,
            "metadata_path": os.path.abspath(self.metadata_path),
            "retrieval_fields_path": os.path.abspath(self.retrieval_fields_path),
            "doc_ids": list(corpus.keys()),
            **meta_stat,
        }
        encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        cache_hash = hashlib.md5(encoded).hexdigest()[:10]
        safe_dataset = self.dataset.replace("/", "__")
        safe_mode = self.retrieval_mode.replace("/", "__")
        return os.path.join(self.cache_dir, f"bm25s_{safe_dataset}_{safe_mode}_{cache_hash}")

    @staticmethod
    def _cache_exists(index_dir: str) -> bool:
        # bm25s creates a directory with several files. The exact filenames can
        # differ across versions, so checking non-empty directory is safer.
        return os.path.isdir(index_dir) and bool(os.listdir(index_dir))

    def _load_cached_index(self, index_dir: str) -> None:
        t0 = now()
        self.bm25 = bm25s.BM25.load(index_dir, load_corpus=True, mmap=self.mmap)
        self.timing["index_load_seconds"] = elapsed(t0)
        self.timing["cache_hit"] = True

        # Prefer the plain doc_ids.json file _build_index always writes.
        # bm25s's own reloaded .corpus attribute wraps each entry as
        # {"id": row_index, "text": original_doc_id}, so a blind str(x) on it
        # (the previous fallback-first approach) stringifies the whole dict
        # instead of the actual doc_id -- silently corrupting every doc_id on
        # any cache-hit run. Only fall back to parsing .corpus for legacy
        # caches that somehow lack doc_ids.json.
        doc_ids_path = os.path.join(index_dir, "doc_ids.json")
        if os.path.exists(doc_ids_path):
            with open(doc_ids_path, "r", encoding="utf-8") as f:
                self.doc_ids = json.load(f)
        else:
            corpus = getattr(self.bm25, "corpus", None)
            if corpus is None:
                raise RuntimeError(
                    f"Cannot recover doc_ids for cached bm25 index at {index_dir}: "
                    f"no doc_ids.json and no bm25.corpus attribute."
                )
            self.doc_ids = [self._extract_doc_id_from_corpus_item(x) for x in corpus]

    @staticmethod
    def _extract_doc_id_from_corpus_item(item):
        if isinstance(item, dict) and "text" in item:
            return str(item["text"])
        return str(item)

    def _build_index(self, corpus: Dict[str, Dict[str, str]], index_dir: str) -> None:
        t0 = now()
        self.doc_ids = list(corpus.keys())
        doc_texts: List[str] = []

        for doc_id in self.doc_ids:
            meta_obj = self.metadata_map.get(doc_id, {})
            corpus_text = corpus[doc_id].get("text", "")

            doc_text = build_document_text(
                meta_obj=meta_obj,
                corpus_text=corpus_text,
                retrieval_mode=self.retrieval_mode,
                field_labels=self.field_labels,
            )
            doc_texts.append(doc_text)

            if self.debug_fields and len(doc_texts) <= self.debug_num_examples:
                print("\n" + "=" * 80)
                print("[debug] EXACT DOCUMENT TEXT SENT TO BM25S TOKENIZER")
                print(f"[debug] doc_id: {doc_id}")
                print(doc_text)
                print("=" * 80)

        self.timing["corpus_prepare_seconds"] = elapsed(t0)

        t0 = now()
        corpus_tokens = bm25s.tokenize(doc_texts, stopwords=self.stopwords)
        self.timing["corpus_tokenize_seconds"] = elapsed(t0)

        t0 = now()
        self.bm25 = bm25s.BM25(
            method=self.bm25_method,
            k1=self.k1,
            b=self.b,
            corpus=self.doc_ids,
        )
        self.bm25.index(corpus_tokens)
        ensure_dir(index_dir)
        self.bm25.save(index_dir, corpus=self.doc_ids)

        # Extra doc_id file for robustness across bm25s versions.
        with open(os.path.join(index_dir, "doc_ids.json"), "w", encoding="utf-8") as f:
            json.dump(self.doc_ids, f, ensure_ascii=False, indent=2)

        self.timing["index_build_seconds"] = elapsed(t0)
        self.timing["cache_hit"] = False

    def _print_retrieval_field_debug(
        self,
        corpus: Dict[str, Dict[str, str]],
        num_examples: int,
    ) -> None:
        print("\n" + "-" * 80)
        print(f"[debug] BM25S retrieval field usage for dataset={self.dataset}, mode={self.retrieval_mode}")
        print(f"[debug] metadata fields: {self.mode_field_debug.get('metadata_fields', [])}")
        print(f"[debug] tag fields: {self.mode_field_debug.get('tag_fields', [])}")
        print("-" * 80)

        shown = 0
        for doc_id in list(corpus.keys()):
            if shown >= num_examples:
                break

            meta_obj = self.metadata_map.get(doc_id, {})
            debug = get_retrieval_field_debug(
                meta_obj=meta_obj,
                retrieval_mode=self.retrieval_mode,
                field_labels=self.field_labels,
                mode_field_debug=self.mode_field_debug,
                preview_chars=700,
            )

            print(f"[debug] doc_id: {doc_id}")
            print(f"[debug] used_fields: {debug['used_fields']}")
            print(f"[debug] missing_or_empty_fields: {debug['missing_or_empty_fields']}")
            if "metadata_text_preview" in debug:
                print(f"[debug] metadata_text_preview:\n{debug['metadata_text_preview']}")
            print("-" * 80)

            shown += 1

    def _format_single_query_results(self, docs: Any, scores: Any) -> Dict[str, float]:
        # bm25s returns arrays with shape (1, k) for one query.
        docs_row = docs[0] if hasattr(docs, "ndim") and getattr(docs, "ndim", 0) > 1 else docs
        scores_row = scores[0] if hasattr(scores, "ndim") and getattr(scores, "ndim", 0) > 1 else scores

        q_results: Dict[str, float] = {}
        for doc_ref, score in zip(docs_row, scores_row):
            doc_id = self._resolve_doc_ref(doc_ref)
            if doc_id is None:
                continue
            q_results[doc_id] = float(score)
        return q_results

    def _format_batch_results(
        self,
        query_ids: List[str],
        docs: Any,
        scores: Any,
    ) -> Dict[str, Dict[str, float]]:
        results: Dict[str, Dict[str, float]] = {}

        for row, qid in enumerate(query_ids):
            q_results: Dict[str, float] = {}
            for doc_ref, score in zip(docs[row], scores[row]):
                doc_id = self._resolve_doc_ref(doc_ref)
                if doc_id is None:
                    continue
                q_results[doc_id] = float(score)
            results[qid] = q_results

        return results

    def _resolve_doc_ref(self, doc_ref: Any) -> Optional[str]:
        if doc_ref is None:
            return None

        # If bm25s returns positional integer ids.
        if isinstance(doc_ref, (int, np.integer)):
            idx = int(doc_ref)
            if idx < 0 or idx >= len(self.doc_ids):
                return None
            return self.doc_ids[idx]

        # If bm25s returns saved corpus values, which we set to doc_ids.
        return str(doc_ref)





# import os
# import re
# import shutil
# import tempfile
# from typing import Any, Dict, Optional

# import pandas as pd
# import pyterrier as pt

# from src.retrievers.text_builder import (
#     build_document_text,
#     get_field_labels_for_mode,
#     load_retrieval_field_config,
# )
# from src.utils.io_utils import load_metadata_jsonl


# def clean_for_pyterrier(text: Any) -> str:
#     text = str(text).lower()
#     text = re.sub(r"[^a-z0-9_]+", " ", text)
#     text = re.sub(r"\s+", " ", text).strip()
#     return text


# class TimedBM25Retriever:
#     """
#     PyTerrier/Terrier BM25 retriever.

#     Uses:
#         pt.terrier.IterDictIndexer
#         pt.terrier.Retriever(..., wmodel="BM25")

#     No Elasticsearch.
#     No cache.
#     """

#     def __init__(
#         self,
#         dataset: str,
#         metadata_path: str,
#         retrieval_mode: str,
#         retrieval_fields_path: str = "src/retrievers/configs/retrieval_fields.yaml",
#         **kwargs: Any,
#     ) -> None:
#         if not pt.java.started():
#             pt.java.init()

#         self.dataset = dataset
#         self.metadata_path = metadata_path
#         self.retrieval_mode = retrieval_mode

#         self.metadata_map = load_metadata_jsonl(metadata_path)

#         cfg = load_retrieval_field_config(retrieval_fields_path)
#         self.field_labels, _ = get_field_labels_for_mode(
#             retrieval_field_config=cfg,
#             dataset=dataset,
#             retrieval_mode=retrieval_mode,
#         )

#         self.index_path: Optional[str] = None
#         self.index_ref = None

#         self.timing = {
#             "retriever": "pyterrier_bm25",
#             "dataset": dataset,
#             "retrieval_mode": retrieval_mode,
#         }

#     def search(
#         self,
#         corpus: Dict[str, Dict[str, str]],
#         queries: Dict[str, str],
#         top_k: int,
#         score_function: Optional[str] = None,
#         **kwargs: Any,
#     ) -> Dict[str, Dict[str, float]]:
#         self._build_index(corpus)

#         query_df = pd.DataFrame(
#             [
#                 {
#                     "qid": str(qid),
#                     "query": clean_for_pyterrier(query),
#                 }
#                 for qid, query in queries.items()
#             ]
#         )

#         retriever = pt.terrier.Retriever(
#             self.index_ref,
#             wmodel="BM25",
#             num_results=top_k,
#             verbose=True,
#         )

#         result_df = retriever.transform(query_df)

#         results: Dict[str, Dict[str, float]] = {}

#         for row in result_df.itertuples(index=False):
#             qid = str(row.qid)
#             doc_id = str(row.docno)
#             score = float(row.score)

#             results.setdefault(qid, {})
#             results[qid][doc_id] = score

#         for qid in queries:
#             results.setdefault(str(qid), {})

#         self._cleanup_index()
#         return results

#     def _build_index(self, corpus: Dict[str, Dict[str, str]]) -> None:
#         self.index_path = tempfile.mkdtemp(prefix="pyterrier_bm25_")

#         docs = []

#         for doc_id, doc in corpus.items():
#             meta_obj = self.metadata_map.get(doc_id, {})
#             corpus_text = doc.get("text", "")

#             text = build_document_text(
#                 meta_obj=meta_obj,
#                 corpus_text=corpus_text,
#                 retrieval_mode=self.retrieval_mode,
#                 field_labels=self.field_labels,
#             )

#             docs.append(
#                 {
#                     "docno": str(doc_id),
#                     "text": clean_for_pyterrier(text),
#                 }
#             )

#         indexer = pt.terrier.IterDictIndexer(
#             self.index_path,
#             meta={"docno": 512},
#             overwrite=True,
#         )

#         self.index_ref = indexer.index(docs)

#     def _cleanup_index(self) -> None:
#         if self.index_path and os.path.exists(self.index_path):
#             shutil.rmtree(self.index_path, ignore_errors=True)



