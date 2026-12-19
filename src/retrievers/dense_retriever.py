import hashlib
import json
import os
from typing import Any, Dict, List, Optional

import numpy as np

try:
    import faiss  # type: ignore
    HAS_FAISS = True
except Exception:
    HAS_FAISS = False

from sentence_transformers import SentenceTransformer

from coir.beir.retrieval.search.base import BaseSearch

from src.config import DEFAULT_EMBED_MODEL
from src.retrievers.text_builder import (
    build_document_text,
    get_field_labels_for_mode,
    get_retrieval_field_debug,
    load_retrieval_field_config,
)
from src.utils.io_utils import ensure_dir, load_metadata_jsonl
from src.utils.system_utils import get_system_snapshot
from src.utils.timing import elapsed, now


CODERANKEMBED_QUERY_PREFIX = "Represent this query for searching relevant code: "

class TimedDenseRetriever(BaseSearch):
    """
    Dense retriever for E5-base, BGE-M3, Jina, Qwen, and other
    SentenceTransformer-compatible embedding models.

    Supported formatting:
    - intfloat/e5-base-v2: query prefix = "query:", document prefix = "passage:"
    - Other models: raw query text and raw document text

    Important fix:
    Some Qwen/Jina-based embedding models crash when an empty string is passed
    to model.encode(). Therefore, this retriever sanitizes all document and
    query texts before encoding.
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
        retrieval_mode: str = "metadata_only",
        debug_fields: bool = True,
        debug_num_examples: int = 3,
        retrieval_fields_path: str = "src/retrievers/configs/retrieval_fields.yaml",
    ) -> None:
        self.dataset = dataset
        self.metadata_path = metadata_path
        self.embed_model_name = embed_model
        self.cache_dir = cache_dir
        self.batch_size = batch_size
        self.use_faiss = use_faiss and HAS_FAISS
        self.measure_query_times = measure_query_times
        self.retrieval_mode = retrieval_mode
        self.debug_fields = debug_fields
        self.debug_num_examples = debug_num_examples
        self.retrieval_fields_path = retrieval_fields_path

        ensure_dir(self.cache_dir)

        self.retrieval_field_config = load_retrieval_field_config(self.retrieval_fields_path)
        self.field_labels, self.mode_field_debug = get_field_labels_for_mode(
            retrieval_field_config=self.retrieval_field_config,
            dataset=self.dataset,
            retrieval_mode=self.retrieval_mode,
        )

        self.timing: Dict[str, Any] = {
            "retriever": "dense",
            "retrieval_mode": self.retrieval_mode,
            "retrieval_fields_path": self.retrieval_fields_path,
            "metadata_fields": self.mode_field_debug.get("metadata_fields", []),
            "tag_fields": self.mode_field_debug.get("tag_fields", []),
            "excluded_metadata_fields": self.mode_field_debug.get("excluded_metadata_fields", []),
            "excluded_tag_fields": self.mode_field_debug.get("excluded_tag_fields", []),
            "model_load_seconds": 0.0,
            "metadata_load_seconds": 0.0,
            "corpus_prepare_seconds": 0.0,
            "corpus_encode_seconds": 0.0,
            "index_build_seconds": 0.0,
            "query_encode_seconds": 0.0,
            "search_seconds_total": 0.0,
            "search_seconds_per_query": [],
            "candidate_count": 0,
            "faiss_enabled": self.use_faiss,
            "empty_doc_text_count": 0,
            "fallback_doc_text_count": 0,
            "empty_query_text_count": 0,
            "system_snapshots": {},
        }

        t0 = now()

        # trust_remote_code=True is needed by several Jina/Qwen-style embedding models.
        self.model = SentenceTransformer(
            self.embed_model_name,
            trust_remote_code=True,
        )

        # Opt-in input cap (env MAX_SEQ_LENGTH) for encoders whose full context
        # does not fit in GPU memory on very long documents (e.g. jina-code at 32k).
        self.max_seq_length_override = os.environ.get("MAX_SEQ_LENGTH")
        if self.max_seq_length_override:
            self.model.max_seq_length = int(self.max_seq_length_override)

        self.timing["model_load_seconds"] = elapsed(t0)
        self.timing["system_snapshots"]["after_model_load"] = get_system_snapshot()

        print("[debug] loaded dense encoder:", self.embed_model_name)
        print("[debug] encoder family:", self._encoder_family())
        print("[debug] model.max_seq_length:", getattr(self.model, "max_seq_length", None))
        print(
            "[debug] tokenizer.model_max_length:",
            getattr(getattr(self.model, "tokenizer", None), "model_max_length", None),
        )

        t0 = now()
        self.metadata_map = load_metadata_jsonl(self.metadata_path)
        self.timing["metadata_load_seconds"] = elapsed(t0)
        self.timing["system_snapshots"]["after_metadata_load"] = get_system_snapshot()

        self.doc_ids: List[str] = []
        self.doc_embeddings: Optional[np.ndarray] = None
        self.index = None

        safe_model = self.embed_model_name.replace("/", "__")
        fields_hash = self._field_config_hash()
        prefix = f"{self.dataset}_{self.retrieval_mode}_{safe_model}_{fields_hash}"
        if self.max_seq_length_override:
            prefix += f"_msl{self.max_seq_length_override}"

        self.doc_ids_path = os.path.join(self.cache_dir, f"{prefix}_doc_ids.json")
        self.emb_path = os.path.join(self.cache_dir, f"{prefix}_embeddings.npy")
        self.faiss_path = os.path.join(self.cache_dir, f"{prefix}.faiss")

    def _field_config_hash(self) -> str:
        payload = {
            "dataset": self.dataset,
            "retrieval_mode": self.retrieval_mode,
            "field_labels": self.field_labels,
        }
        encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.md5(encoded).hexdigest()[:8]

    def _model_name_lower(self) -> str:
        return self.embed_model_name.lower()

    def _is_e5_base_model(self) -> bool:
        name = self._model_name_lower()
        return "intfloat/e5-base-v2" in name or name.endswith("e5-base-v2")

    def _is_bge_m3_model(self) -> bool:
        name = self._model_name_lower()
        return "baai/bge-m3" in name or name.endswith("bge-m3")

    def _is_jina_model(self) -> bool:
        name = self._model_name_lower()
        return "jina" in name

    def _is_qwen_model(self) -> bool:
        name = self._model_name_lower()
        return "qwen" in name

    def _is_coderankembed_model(self) -> bool:
        return "coderankembed" in self._model_name_lower()

    def _is_sfr_code_model(self) -> bool:
        return "sfr-embedding-code" in self._model_name_lower()

    def _encoder_family(self) -> str:
        if self._is_e5_base_model():
            return "e5-base"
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
        """
        E5-base expects 'passage: ...'.
        Most other embedding models should receive raw document text.
        """
        if self._is_e5_base_model():
            return "passage: " + doc_text
        return doc_text

    def _format_query_for_encoder(self, query_text: str) -> str:
        """
        E5-base expects 'query: ...'.
        Most other embedding models should receive raw query text.
        """
        if self._is_e5_base_model():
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
        Ensure the encoder never receives an empty string.

        Priority:
        1. Use text if non-empty.
        2. Use fallback if non-empty.
        3. Use placeholder.
        """
        if isinstance(text, str) and text.strip():
            return text.strip()

        if text is not None and not isinstance(text, str):
            text = str(text)
            if text.strip():
                return text.strip()

        if isinstance(fallback, str) and fallback.strip():
            return fallback.strip()

        return placeholder

    def search(
        self,
        corpus: Dict[str, Dict[str, str]],
        queries: Dict[str, str],
        top_k: int,
        score_function: Optional[str] = None,
        **kwargs: Any,
    ) -> Dict[str, Dict[str, float]]:
        self._load_or_build_index(corpus)
        assert self.doc_embeddings is not None

        query_ids = list(queries.keys())
        query_embeddings = self._encode_queries(queries)

        if self.use_faiss and self.index is not None:
            results = self._search_faiss(query_ids, query_embeddings, top_k)
        else:
            results = self._search_numpy(query_ids, query_embeddings, top_k)

        self.timing["system_snapshots"]["after_search"] = get_system_snapshot()
        return results

    def _load_or_build_index(self, corpus: Dict[str, Dict[str, str]]) -> None:
        if self.doc_embeddings is not None:
            return

        self.timing["candidate_count"] = len(corpus)

        if self.debug_fields:
            self._print_retrieval_field_debug(
                corpus=corpus,
                num_examples=self.debug_num_examples,
            )

        if os.path.exists(self.doc_ids_path) and os.path.exists(self.emb_path):
            self._load_cached_index()
        else:
            self._build_index(corpus)

    def _print_retrieval_field_debug(
        self,
        corpus: Dict[str, Dict[str, str]],
        num_examples: int = 3,
    ) -> None:
        print("\n" + "-" * 80)
        print(
            f"[debug] dense retrieval field usage for "
            f"dataset={self.dataset}, mode={self.retrieval_mode}"
        )
        print(f"[debug] retrieval_fields_path: {self.retrieval_fields_path}")
        print(f"[debug] metadata fields: {self.mode_field_debug.get('metadata_fields', [])}")
        print(f"[debug] tag fields: {self.mode_field_debug.get('tag_fields', [])}")
        print(
            f"[debug] excluded metadata fields: "
            f"{self.mode_field_debug.get('excluded_metadata_fields', [])}"
        )
        print(
            f"[debug] excluded tag fields: "
            f"{self.mode_field_debug.get('excluded_tag_fields', [])}"
        )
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
            print(f"[debug] metadata_text_preview:\n{debug['metadata_text_preview']}")
            print("-" * 80)

            shown += 1

    def _load_cached_index(self) -> None:
        t0 = now()

        with open(self.doc_ids_path, "r", encoding="utf-8") as f:
            self.doc_ids = json.load(f)

        self.doc_embeddings = np.load(self.emb_path).astype("float32")
        self.timing["corpus_prepare_seconds"] = elapsed(t0)

        if self.use_faiss:
            t0 = now()
            if os.path.exists(self.faiss_path):
                self.index = faiss.read_index(self.faiss_path)
            else:
                self.index = faiss.IndexFlatIP(self.doc_embeddings.shape[1])
                self.index.add(self.doc_embeddings)
                faiss.write_index(self.index, self.faiss_path)
            self.timing["index_build_seconds"] = elapsed(t0)

        self.timing["system_snapshots"]["after_cache_load"] = get_system_snapshot()

    def _build_index(self, corpus: Dict[str, Dict[str, str]]) -> None:
        t0 = now()

        self.doc_ids = list(corpus.keys())
        corpus_texts: List[str] = []

        empty_doc_count = 0
        fallback_doc_count = 0

        for doc_id in self.doc_ids:
            meta_obj = self.metadata_map.get(doc_id, {})
            corpus_text = corpus[doc_id].get("text", "")

            doc_text = build_document_text(
                meta_obj=meta_obj,
                corpus_text=corpus_text,
                retrieval_mode=self.retrieval_mode,
                field_labels=self.field_labels,
            )

            # Critical fix:
            # If metadata-only text is empty, fall back to corpus_text.
            # If corpus_text is also empty, use a placeholder.
            original_doc_text = doc_text

            doc_text = self._sanitize_text(
                text=doc_text,
                fallback=corpus_text,
                placeholder="empty code artifact",
            )

            if not isinstance(original_doc_text, str) or not original_doc_text.strip():
                if isinstance(corpus_text, str) and corpus_text.strip():
                    fallback_doc_count += 1
                else:
                    empty_doc_count += 1

            encoder_text = self._format_document_for_encoder(doc_text)

            # Final guard after model-specific formatting.
            encoder_text = self._sanitize_text(
                text=encoder_text,
                fallback=None,
                placeholder="empty code artifact",
            )

            corpus_texts.append(encoder_text)

            if self.debug_fields and len(corpus_texts) <= self.debug_num_examples:
                print("\n" + "=" * 80)
                print("[debug] EXACT DOCUMENT TEXT SENT TO DENSE ENCODER")
                print(f"[debug] doc_id: {doc_id}")
                print(encoder_text)
                print("=" * 80)

        self.timing["empty_doc_text_count"] = empty_doc_count
        self.timing["fallback_doc_text_count"] = fallback_doc_count

        print(f"[debug] fallback_doc_text_count: {fallback_doc_count}")
        print(f"[debug] empty_doc_text_count: {empty_doc_count}")

        # Absolute safety check before encoding.
        bad_indices = [
            i for i, text in enumerate(corpus_texts)
            if not isinstance(text, str) or not text.strip()
        ]
        if bad_indices:
            raise ValueError(
                f"Found {len(bad_indices)} empty corpus texts before encoding. "
                f"First bad indices: {bad_indices[:10]}"
            )

        self.timing["corpus_prepare_seconds"] = elapsed(t0)

        t0 = now()
        embeddings = self.model.encode(
            corpus_texts,
            batch_size=self.batch_size,
            show_progress_bar=True,
            normalize_embeddings=True,
        )
        self.doc_embeddings = np.asarray(embeddings, dtype="float32")
        self.timing["corpus_encode_seconds"] = elapsed(t0)

        with open(self.doc_ids_path, "w", encoding="utf-8") as f:
            json.dump(self.doc_ids, f, indent=2, ensure_ascii=False)

        np.save(self.emb_path, self.doc_embeddings)

        if self.use_faiss:
            t0 = now()
            self.index = faiss.IndexFlatIP(self.doc_embeddings.shape[1])
            self.index.add(self.doc_embeddings)
            faiss.write_index(self.index, self.faiss_path)
            self.timing["index_build_seconds"] = elapsed(t0)

        self.timing["system_snapshots"]["after_index_build"] = get_system_snapshot()

    def _encode_queries(self, queries: Dict[str, str]) -> np.ndarray:
        query_texts: List[str] = []

        empty_query_count = 0

        for text in queries.values():
            original_text = text

            safe_query = self._sanitize_text(
                text=text,
                fallback=None,
                placeholder="empty query",
            )

            if not isinstance(original_text, str) or not original_text.strip():
                empty_query_count += 1

            query_texts.append(self._format_query_for_encoder(safe_query))

        self.timing["empty_query_text_count"] = empty_query_count
        print(f"[debug] empty_query_text_count: {empty_query_count}")

        # Final guard before encoding.
        bad_indices = [
            i for i, text in enumerate(query_texts)
            if not isinstance(text, str) or not text.strip()
        ]
        if bad_indices:
            raise ValueError(
                f"Found {len(bad_indices)} empty query texts before encoding. "
                f"First bad indices: {bad_indices[:10]}"
            )

        if self.debug_fields:
            query_items = list(queries.items())[: self.debug_num_examples]
            for idx, (qid, _qtext) in enumerate(query_items):
                print("\n" + "=" * 80)
                print("[debug] EXACT QUERY TEXT SENT TO DENSE ENCODER")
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
        self.timing["system_snapshots"]["after_query_encode"] = get_system_snapshot()

        return query_embeddings

    def _search_faiss(
        self,
        query_ids: List[str],
        query_embeddings: np.ndarray,
        top_k: int,
    ) -> Dict[str, Dict[str, float]]:
        results: Dict[str, Dict[str, float]] = {}

        if self.measure_query_times:
            q_times: List[float] = []

            for i, qid in enumerate(query_ids):
                t0 = now()
                scores, indices = self.index.search(query_embeddings[i:i + 1], top_k)
                q_times.append(elapsed(t0))

                q_results: Dict[str, float] = {}
                for score, idx in zip(scores[0], indices[0]):
                    if idx < 0:
                        continue
                    q_results[self.doc_ids[idx]] = float(score)

                results[qid] = q_results

            self.timing["search_seconds_per_query"] = q_times
            self.timing["search_seconds_total"] = float(sum(q_times))

        else:
            t0 = now()
            scores, indices = self.index.search(query_embeddings, top_k)
            self.timing["search_seconds_total"] = elapsed(t0)

            for row, qid in enumerate(query_ids):
                q_results: Dict[str, float] = {}
                for score, idx in zip(scores[row], indices[row]):
                    if idx < 0:
                        continue
                    q_results[self.doc_ids[idx]] = float(score)

                results[qid] = q_results

        return results

    def _search_numpy(
        self,
        query_ids: List[str],
        query_embeddings: np.ndarray,
        top_k: int,
    ) -> Dict[str, Dict[str, float]]:
        assert self.doc_embeddings is not None

        results: Dict[str, Dict[str, float]] = {}

        if self.measure_query_times:
            q_times: List[float] = []

            for i, qid in enumerate(query_ids):
                t0 = now()
                sim = np.matmul(query_embeddings[i:i + 1], self.doc_embeddings.T)
                top_idx = np.argsort(-sim[0])[:top_k]
                q_times.append(elapsed(t0))

                results[qid] = {
                    self.doc_ids[idx]: float(sim[0, idx])
                    for idx in top_idx
                }

            self.timing["search_seconds_per_query"] = q_times
            self.timing["search_seconds_total"] = float(sum(q_times))

        else:
            t0 = now()
            sim = np.matmul(query_embeddings, self.doc_embeddings.T)
            self.timing["search_seconds_total"] = elapsed(t0)

            for row, qid in enumerate(query_ids):
                top_idx = np.argsort(-sim[row])[:top_k]
                results[qid] = {
                    self.doc_ids[idx]: float(sim[row, idx])
                    for idx in top_idx
                }

        return results



