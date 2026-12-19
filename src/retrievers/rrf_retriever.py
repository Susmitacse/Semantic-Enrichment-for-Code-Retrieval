import hashlib
import json
import os
import re
from collections import defaultdict
from typing import Any, Dict, List, Optional

import numpy as np
import bm25s

try:
    import faiss  # type: ignore
    HAS_FAISS = True
except Exception:
    HAS_FAISS = False

from sentence_transformers import SentenceTransformer

from coir.beir.retrieval.search.base import BaseSearch

from src.config import DEFAULT_EMBED_MODEL
from src.retrievers.text_builder import (
    build_code_text,
    build_metadata_text,
    get_field_labels_for_mode,
    load_retrieval_field_config,
)
from src.utils.io_utils import ensure_dir, load_metadata_jsonl
from src.utils.system_utils import get_system_snapshot
from src.utils.timing import elapsed, now


def _tokenize(text: str) -> List[str]:
    """
    Lightweight tokenizer kept for compatibility/debugging.
    BM25S uses its own tokenizer internally in _BM25Index.
    """
    if not text:
        return []
    text = text.lower()
    return re.findall(r"[a-zA-Z_][a-zA-Z0-9_\.]*|\d+", text)


def reciprocal_rank_fusion(
    rankings: List[Dict[str, float]],
    top_k: int,
    rrf_k: int = 60,
    weights: Optional[List[float]] = None,
) -> Dict[str, float]:
    """
    Fuse multiple ranked lists using Reciprocal Rank Fusion.

    score(d) = sum_i weight_i * 1 / (rrf_k + rank_i(d))

    rank is 1-based.
    """
    if weights is None:
        weights = [1.0] * len(rankings)

    if len(weights) != len(rankings):
        raise ValueError("weights length must match rankings length")

    scores: Dict[str, float] = defaultdict(float)

    for ranking, weight in zip(rankings, weights):
        sorted_doc_ids = [
            doc_id
            for doc_id, _ in sorted(
                ranking.items(),
                key=lambda x: x[1],
                reverse=True,
            )
        ]

        for rank, doc_id in enumerate(sorted_doc_ids, start=1):
            scores[doc_id] += weight * (1.0 / (rrf_k + rank))

    return dict(
        sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
    )


CODERANKEMBED_QUERY_PREFIX = "Represent this query for searching relevant code: "

class _BM25Index:
    """
    Fast BM25 wrapper using bm25s.

    Public API:
        index = _BM25Index(doc_ids, doc_texts)
        results = index.search(query, top_k)

    Output:
        Dict[doc_id, score]
    """

    def __init__(
        self,
        doc_ids: List[str],
        doc_texts: List[str],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.doc_ids = doc_ids
        self.k1 = k1
        self.b = b

        # BM25S can also behave badly with empty documents, so sanitize here too.
        safe_doc_texts = [
            text if isinstance(text, str) and text.strip() else "empty document"
            for text in doc_texts
        ]

        self.corpus_tokens = bm25s.tokenize(
            safe_doc_texts,
            lower=True,
            show_progress=False,
        )

        self.retriever = bm25s.BM25(
            k1=self.k1,
            b=self.b,
            method="lucene",
        )

        self.retriever.index(
            self.corpus_tokens,
            show_progress=True,
        )

    def search(self, query: str, top_k: int) -> Dict[str, float]:
        if not query or not str(query).strip() or top_k <= 0:
            query = "empty query"

        query_tokens = bm25s.tokenize(
            query,
            lower=True,
            show_progress=False,
        )

        results, scores = self.retriever.retrieve(
            query_tokens,
            k=top_k,
            show_progress=False,
        )

        out: Dict[str, float] = {}

        if results is None or scores is None or len(results) == 0:
            return out

        result_row = results[0]
        score_row = scores[0]

        doc_id_set = None

        for item, score in zip(result_row, score_row):
            try:
                idx = int(item)
                if 0 <= idx < len(self.doc_ids):
                    out[self.doc_ids[idx]] = float(score)
                continue
            except Exception:
                pass

            if doc_id_set is None:
                doc_id_set = set(self.doc_ids)

            item_str = str(item)
            if item_str in doc_id_set:
                out[item_str] = float(score)

        return out


class TimedRRFHybridRetriever(BaseSearch):
    """
    Reciprocal Rank Fusion retriever.

    It builds two independent document rankings:

    1. Metadata-side ranking:
       - metadata fields only, or metadata + tags
       - controlled by retrieval_mode:
         - rrf_metadata_code
         - rrf_metadata_tags_code

    2. Code-side ranking:
       - raw corpus text/code only

    Then it fuses both rankings using RRF.

    backend:
    - dense: dense metadata ranking + dense code ranking
    - bm25: BM25S metadata ranking + BM25S code ranking

    Dense model formatting:
    - E5-base/e5-small:
        query    -> "query: <query>"
        document -> "passage: <document>"
    - BGE-M3/Jina/Qwen/other non-E5 SentenceTransformer models:
        query    -> raw query
        document -> raw metadata/code text

    Important Jina/Qwen fix:
    - Jina code embeddings are Qwen-based and may crash if an empty string
      is passed to encode().
    - This retriever sanitizes metadata, code, and query text before encoding.
    """

    def __init__(
        self,
        dataset: str,
        metadata_path: str,
        embed_model: str = DEFAULT_EMBED_MODEL,
        cache_dir: str = "cache",
        batch_size: int = 32,
        use_faiss: bool = True,
        measure_query_times: bool = True,
        retrieval_mode: str = "rrf_metadata_code",
        retrieval_fields_path: str = "src/retrievers/configs/retrieval_fields.yaml",
        backend: str = "dense",
        rrf_k: int = 60,
        metadata_weight: float = 1.0,
        code_weight: float = 1.0,
        bm25_k1: float = 1.5,
        bm25_b: float = 0.75,
        rrf_candidate_k: int = 1000,
        debug_fields: bool = True,
        debug_num_examples: int = 3,
    ) -> None:
        if retrieval_mode not in {
            "rrf_metadata_code",
            "rrf_metadata_tags_code",
            "rrf_doc2query_code",
        }:
            raise ValueError(
                "TimedRRFHybridRetriever supports only "
                "'rrf_metadata_code', 'rrf_metadata_tags_code', or "
                "'rrf_doc2query_code'."
            )

        if backend not in {"dense", "bm25"}:
            raise ValueError("backend must be either 'dense' or 'bm25'.")

        self.dataset = dataset
        self.metadata_path = metadata_path
        self.embed_model_name = embed_model
        self.cache_dir = cache_dir
        self.batch_size = batch_size
        self.use_faiss = use_faiss and HAS_FAISS
        self.measure_query_times = measure_query_times
        self.retrieval_mode = retrieval_mode
        self.retrieval_fields_path = retrieval_fields_path
        self.backend = backend
        self.rrf_k = rrf_k
        self.metadata_weight = metadata_weight
        self.code_weight = code_weight
        self.bm25_k1 = bm25_k1
        self.bm25_b = bm25_b
        self.rrf_candidate_k = rrf_candidate_k
        self.debug_fields = debug_fields
        self.debug_num_examples = debug_num_examples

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

        self.model = None
        self.doc_ids: List[str] = []

        self.metadata_embeddings: Optional[np.ndarray] = None
        self.code_embeddings: Optional[np.ndarray] = None
        self.metadata_index = None
        self.code_index = None

        self.metadata_bm25: Optional[_BM25Index] = None
        self.code_bm25: Optional[_BM25Index] = None

        self.index_built = False

        self.timing: Dict[str, Any] = {
            "retriever": "rrf_hybrid",
            "backend": self.backend,
            "retrieval_mode": self.retrieval_mode,
            "rrf_k": self.rrf_k,
            "metadata_weight": self.metadata_weight,
            "code_weight": self.code_weight,
            "rrf_candidate_k": self.rrf_candidate_k,
            "metadata_fields": self.mode_field_debug.get("metadata_fields", []),
            "tag_fields": self.mode_field_debug.get("tag_fields", []),
            "metadata_load_seconds": round(self.metadata_load_seconds, 4),
            "model_load_seconds": 0.0,
            "corpus_prepare_seconds": 0.0,
            "corpus_encode_seconds": 0.0,
            "index_build_seconds": 0.0,
            "query_encode_seconds": 0.0,
            "search_seconds_total": 0.0,
            "search_seconds_per_query": [],
            "candidate_count": 0,
            "faiss_enabled": self.use_faiss if self.backend == "dense" else False,
            "empty_metadata_count": 0,
            "empty_code_count": 0,
            "empty_query_count": 0,
            "metadata_fallback_to_code_count": 0,
            "code_fallback_to_metadata_count": 0,
            "system_snapshots": {},
        }

        if self.backend == "dense":
            t0 = now()

            # Required/safe for Jina, Qwen and many custom SentenceTransformer models.
            self.model = SentenceTransformer(
                self.embed_model_name,
                trust_remote_code=True,
            )

            self.timing["model_load_seconds"] = elapsed(t0)
            self.timing["system_snapshots"]["after_model_load"] = get_system_snapshot()

            print("[debug] loaded RRF dense encoder:", self.embed_model_name)
            print("[debug] encoder family:", self._encoder_family())
            print("[debug] model.max_seq_length:", getattr(self.model, "max_seq_length", None))
            print(
                "[debug] tokenizer.model_max_length:",
                getattr(getattr(self.model, "tokenizer", None), "model_max_length", None),
            )

        safe_model = self.embed_model_name.replace("/", "__")
        fields_hash = self._field_config_hash()
        prefix = f"{self.dataset}_{self.retrieval_mode}_{self.backend}_{safe_model}_{fields_hash}"

        self.doc_ids_path = os.path.join(self.cache_dir, f"{prefix}_doc_ids.json")
        self.metadata_emb_path = os.path.join(self.cache_dir, f"{prefix}_metadata_embeddings.npy")
        self.code_emb_path = os.path.join(self.cache_dir, f"{prefix}_code_embeddings.npy")
        self.metadata_faiss_path = os.path.join(self.cache_dir, f"{prefix}_metadata.faiss")
        self.code_faiss_path = os.path.join(self.cache_dir, f"{prefix}_code.faiss")

    def _field_config_hash(self) -> str:
        payload = {
            "dataset": self.dataset,
            "retrieval_mode": self.retrieval_mode,
            "field_labels": self.field_labels,
            "backend": self.backend,
            "metadata_weight": self.metadata_weight,
            "code_weight": self.code_weight,
            "bm25_k1": self.bm25_k1,
            "bm25_b": self.bm25_b,
            # Important: force new cache after sanitization changes.
            "sanitize_version": "jina_safe_v1",
        }
        encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.md5(encoded).hexdigest()[:8]

    def _model_name_lower(self) -> str:
        return self.embed_model_name.lower()

    def _is_e5_model(self) -> bool:
        name = self._model_name_lower()
        return "intfloat/e5-base-v2" in name or "intfloat/e5-small-v2" in name

    def _is_bge_m3_model(self) -> bool:
        name = self._model_name_lower()
        return "baai/bge-m3" in name or name.endswith("bge-m3")

    def _is_jina_model(self) -> bool:
        return "jina" in self._model_name_lower()

    def _is_qwen_model(self) -> bool:
        return "qwen" in self._model_name_lower()

    def _is_coderankembed_model(self) -> bool:
        return "coderankembed" in self._model_name_lower()

    def _is_sfr_code_model(self) -> bool:
        return "sfr-embedding-code" in self._model_name_lower()

    def _encoder_family(self) -> str:
        if self._is_e5_model():
            return "e5"
        if self._is_bge_m3_model():
            return "bge-m3"
        if self._is_jina_model():
            return "jina"
        if self._is_coderankembed_model():
            return "coderankembed"
        if self._is_sfr_code_model():
            return "sfr-code"
        if self._is_qwen_model():
            return "qwen"
        return "raw-sentence-transformer"

    def _format_document_for_encoder(self, doc_text: str) -> str:
        if self._is_e5_model():
            return "passage: " + doc_text
        return doc_text

    def _format_query_for_encoder(self, query_text: str) -> str:
        if self._is_e5_model():
            return "query: " + query_text
        if self._is_coderankembed_model():
            # Required task instruction prefix (nomic-ai/CodeRankEmbed model card).
            return CODERANKEMBED_QUERY_PREFIX + query_text
        return query_text

    def _sanitize_text(
        self,
        text: Any,
        fallback: Optional[str] = None,
        placeholder: str = "empty text",
    ) -> str:
        """
        Ensure encoder/index never receives an empty string.
        This fixes Jina/Qwen RuntimeError: shape [batch, 0, ...].
        """
        if isinstance(text, str) and text.strip():
            return text.strip()

        if text is not None and not isinstance(text, str):
            converted = str(text)
            if converted.strip():
                return converted.strip()

        if isinstance(fallback, str) and fallback.strip():
            return fallback.strip()

        return placeholder

    def _assert_no_empty_texts(self, texts: List[str], name: str) -> None:
        bad_indices = [
            i for i, text in enumerate(texts)
            if not isinstance(text, str) or not text.strip()
        ]
        if bad_indices:
            raise ValueError(
                f"{name} contains {len(bad_indices)} empty strings. "
                f"First bad indices: {bad_indices[:10]}"
            )

    def search(
        self,
        corpus: Dict[str, Dict[str, str]],
        queries: Dict[str, str],
        top_k: int,
        score_function: Optional[str] = None,
        **kwargs: Any,
    ) -> Dict[str, Dict[str, float]]:
        if not self.index_built:
            self._build_or_load_indexes(corpus)

        candidate_k = max(top_k, self.rrf_candidate_k)
        results: Dict[str, Dict[str, float]] = {}

        q_times: List[float] = []
        total_start = now()

        if self.backend == "dense":
            query_embeddings = self._encode_queries(queries)
        else:
            query_embeddings = None

        for q_idx, (qid, query_text) in enumerate(queries.items()):
            t0 = now()

            safe_query_text = self._sanitize_text(
                query_text,
                placeholder="empty query",
            )

            if self.backend == "dense":
                assert query_embeddings is not None
                metadata_ranking = self._dense_search_one(
                    query_embeddings[q_idx:q_idx + 1],
                    which="metadata",
                    top_k=candidate_k,
                )
                code_ranking = self._dense_search_one(
                    query_embeddings[q_idx:q_idx + 1],
                    which="code",
                    top_k=candidate_k,
                )
            else:
                assert self.metadata_bm25 is not None
                assert self.code_bm25 is not None
                metadata_ranking = self.metadata_bm25.search(safe_query_text, candidate_k)
                code_ranking = self.code_bm25.search(safe_query_text, candidate_k)

            fused = reciprocal_rank_fusion(
                rankings=[metadata_ranking, code_ranking],
                top_k=top_k,
                rrf_k=self.rrf_k,
                weights=[self.metadata_weight, self.code_weight],
            )

            results[qid] = fused
            q_times.append(elapsed(t0))

        self.timing["search_seconds_total"] = elapsed(total_start)
        self.timing["search_seconds_per_query"] = q_times
        self.timing["system_snapshots"]["after_search"] = get_system_snapshot()

        return results

    def _build_or_load_indexes(self, corpus: Dict[str, Dict[str, str]]) -> None:
        self.timing["candidate_count"] = len(corpus)

        self.doc_ids = list(corpus.keys())
        metadata_texts: List[str] = []
        code_texts: List[str] = []

        empty_metadata_count = 0
        empty_code_count = 0
        metadata_fallback_to_code_count = 0
        code_fallback_to_metadata_count = 0

        t0 = now()

        for doc_id in self.doc_ids:
            meta_obj = self.metadata_map.get(doc_id, {})
            corpus_text = corpus[doc_id].get("text", "")

            raw_metadata_text = build_metadata_text(
                meta_obj=meta_obj,
                field_labels=self.field_labels,
            )
            raw_code_text = build_code_text(corpus_text)

            raw_metadata_empty = not isinstance(raw_metadata_text, str) or not raw_metadata_text.strip()
            raw_code_empty = not isinstance(raw_code_text, str) or not raw_code_text.strip()

            if raw_metadata_empty:
                empty_metadata_count += 1
            if raw_code_empty:
                empty_code_count += 1

            metadata_text = self._sanitize_text(
                text=raw_metadata_text,
                fallback=raw_code_text,
                placeholder="empty metadata artifact",
            )
            code_text = self._sanitize_text(
                text=raw_code_text,
                fallback=metadata_text,
                placeholder="empty code artifact",
            )

            if raw_metadata_empty and isinstance(raw_code_text, str) and raw_code_text.strip():
                metadata_fallback_to_code_count += 1
            if raw_code_empty and isinstance(metadata_text, str) and metadata_text.strip():
                code_fallback_to_metadata_count += 1

            metadata_texts.append(metadata_text)
            code_texts.append(code_text)

            if self.debug_fields and len(metadata_texts) <= self.debug_num_examples:
                print("\n" + "=" * 80)
                print("[debug] RRF METADATA-SIDE DOCUMENT TEXT")
                print(f"[debug] doc_id: {doc_id}")
                print(metadata_text)
                print("-" * 80)
                print("[debug] RRF CODE-SIDE DOCUMENT TEXT")
                print(f"[debug] doc_id: {doc_id}")
                print(code_text[:2000])
                print("=" * 80)

        self.timing["empty_metadata_count"] = empty_metadata_count
        self.timing["empty_code_count"] = empty_code_count
        self.timing["metadata_fallback_to_code_count"] = metadata_fallback_to_code_count
        self.timing["code_fallback_to_metadata_count"] = code_fallback_to_metadata_count

        print(f"[debug] empty_metadata_count: {empty_metadata_count}")
        print(f"[debug] empty_code_count: {empty_code_count}")
        print(f"[debug] metadata_fallback_to_code_count: {metadata_fallback_to_code_count}")
        print(f"[debug] code_fallback_to_metadata_count: {code_fallback_to_metadata_count}")

        self._assert_no_empty_texts(metadata_texts, "metadata_texts")
        self._assert_no_empty_texts(code_texts, "code_texts")

        self.timing["corpus_prepare_seconds"] = elapsed(t0)

        if self.backend == "dense":
            self._build_or_load_dense_indexes(metadata_texts, code_texts)
        else:
            self._build_bm25_indexes(metadata_texts, code_texts)

        self.index_built = True

    def _build_or_load_dense_indexes(
        self,
        metadata_texts: List[str],
        code_texts: List[str],
    ) -> None:
        if (
            os.path.exists(self.doc_ids_path)
            and os.path.exists(self.metadata_emb_path)
            and os.path.exists(self.code_emb_path)
        ):
            t0 = now()
            with open(self.doc_ids_path, "r", encoding="utf-8") as f:
                self.doc_ids = json.load(f)

            self.metadata_embeddings = np.load(self.metadata_emb_path).astype("float32")
            self.code_embeddings = np.load(self.code_emb_path).astype("float32")
            self.timing["corpus_encode_seconds"] = elapsed(t0)
        else:
            assert self.model is not None

            metadata_encoder_texts = [
                self._format_document_for_encoder(
                    self._sanitize_text(text, placeholder="empty metadata artifact")
                )
                for text in metadata_texts
            ]
            code_encoder_texts = [
                self._format_document_for_encoder(
                    self._sanitize_text(text, placeholder="empty code artifact")
                )
                for text in code_texts
            ]

            self._assert_no_empty_texts(metadata_encoder_texts, "metadata_encoder_texts")
            self._assert_no_empty_texts(code_encoder_texts, "code_encoder_texts")

            if self.debug_fields:
                for idx in range(min(self.debug_num_examples, len(metadata_encoder_texts))):
                    print("\n" + "=" * 80)
                    print("[debug] RRF EXACT METADATA TEXT SENT TO DENSE ENCODER")
                    print(metadata_encoder_texts[idx])
                    print("-" * 80)
                    print("[debug] RRF EXACT CODE TEXT SENT TO DENSE ENCODER")
                    print(code_encoder_texts[idx][:2000])
                    print("=" * 80)

            t0 = now()
            metadata_embeddings = self.model.encode(
                metadata_encoder_texts,
                batch_size=self.batch_size,
                show_progress_bar=True,
                normalize_embeddings=True,
            )
            code_embeddings = self.model.encode(
                code_encoder_texts,
                batch_size=self.batch_size,
                show_progress_bar=True,
                normalize_embeddings=True,
            )
            self.metadata_embeddings = np.asarray(metadata_embeddings, dtype="float32")
            self.code_embeddings = np.asarray(code_embeddings, dtype="float32")
            self.timing["corpus_encode_seconds"] = elapsed(t0)

            with open(self.doc_ids_path, "w", encoding="utf-8") as f:
                json.dump(self.doc_ids, f, indent=2, ensure_ascii=False)

            np.save(self.metadata_emb_path, self.metadata_embeddings)
            np.save(self.code_emb_path, self.code_embeddings)

        assert self.metadata_embeddings is not None
        assert self.code_embeddings is not None

        if self.use_faiss:
            t0 = now()
            if os.path.exists(self.metadata_faiss_path):
                self.metadata_index = faiss.read_index(self.metadata_faiss_path)
            else:
                self.metadata_index = faiss.IndexFlatIP(self.metadata_embeddings.shape[1])
                self.metadata_index.add(self.metadata_embeddings)
                faiss.write_index(self.metadata_index, self.metadata_faiss_path)

            if os.path.exists(self.code_faiss_path):
                self.code_index = faiss.read_index(self.code_faiss_path)
            else:
                self.code_index = faiss.IndexFlatIP(self.code_embeddings.shape[1])
                self.code_index.add(self.code_embeddings)
                faiss.write_index(self.code_index, self.code_faiss_path)

            self.timing["index_build_seconds"] = elapsed(t0)

    def _build_bm25_indexes(
        self,
        metadata_texts: List[str],
        code_texts: List[str],
    ) -> None:
        t0 = now()
        self.metadata_bm25 = _BM25Index(
            doc_ids=self.doc_ids,
            doc_texts=metadata_texts,
            k1=self.bm25_k1,
            b=self.bm25_b,
        )
        self.code_bm25 = _BM25Index(
            doc_ids=self.doc_ids,
            doc_texts=code_texts,
            k1=self.bm25_k1,
            b=self.bm25_b,
        )
        self.timing["index_build_seconds"] = elapsed(t0)

    def _encode_queries(self, queries: Dict[str, str]) -> np.ndarray:
        assert self.model is not None

        query_texts: List[str] = []
        empty_query_count = 0

        for text in queries.values():
            if not isinstance(text, str) or not text.strip():
                empty_query_count += 1

            safe_query = self._sanitize_text(
                text=text,
                placeholder="empty query",
            )
            query_texts.append(self._format_query_for_encoder(safe_query))

        self.timing["empty_query_count"] = empty_query_count
        print(f"[debug] empty_query_count: {empty_query_count}")

        self._assert_no_empty_texts(query_texts, "query_texts")

        if self.debug_fields:
            for idx, (qid, _) in enumerate(list(queries.items())[: self.debug_num_examples]):
                print("\n" + "=" * 80)
                print("[debug] RRF EXACT QUERY TEXT SENT TO DENSE ENCODER")
                print(f"[debug] query_id: {qid}")
                print(query_texts[idx])
                print("=" * 80)

        t0 = now()
        query_embeddings = self.model.encode(
            query_texts,
            batch_size=self.batch_size,
            show_progress_bar=True,
            normalize_embeddings=True,
        )
        query_embeddings = np.asarray(query_embeddings, dtype="float32")
        self.timing["query_encode_seconds"] = elapsed(t0)
        return query_embeddings

    def _dense_search_one(
        self,
        query_embedding: np.ndarray,
        which: str,
        top_k: int,
    ) -> Dict[str, float]:
        if which == "metadata":
            embeddings = self.metadata_embeddings
            index = self.metadata_index
        elif which == "code":
            embeddings = self.code_embeddings
            index = self.code_index
        else:
            raise ValueError("which must be either metadata or code.")

        assert embeddings is not None

        if self.use_faiss and index is not None:
            scores, indices = index.search(query_embedding, top_k)

            out: Dict[str, float] = {}
            for score, idx in zip(scores[0], indices[0]):
                if idx < 0:
                    continue
                out[self.doc_ids[idx]] = float(score)
            return out

        sim = np.matmul(query_embedding, embeddings.T)
        top_idx = np.argsort(-sim[0])[:top_k]

        return {
            self.doc_ids[idx]: float(sim[0, idx])
            for idx in top_idx
        }


