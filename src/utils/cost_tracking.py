"""
Cost/usage tracking for LLM-backed generation and reranking calls.

Captures token usage + wall-clock latency per call so that generation
(metadata/doc2query/HyDE) and reranking runs can report:
  - number of LLM calls
  - prompt/completion/total tokens
  - wall-clock time per call and in total, broken down by call type ("tag")

IDA is an internal, non-billed API, so no dollar-cost conversion is performed --
only token counts and timing are recorded.
"""

import json
import os
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class _CallTimer:
    elapsed_seconds: float = 0.0


@dataclass
class CostTracker:
    name: str = ""
    calls: List[Dict[str, Any]] = field(default_factory=list)

    @staticmethod
    @contextmanager
    def time_call():
        timer = _CallTimer()
        t0 = time.perf_counter()
        try:
            yield timer
        finally:
            timer.elapsed_seconds = time.perf_counter() - t0

    @staticmethod
    def _extract_usage(response: Any) -> Dict[str, Optional[int]]:
        """
        Best-effort extraction of token usage from an OpenAI-compatible response.

        Both client.responses.create(...) (used for generation) and
        client.completions.create(...) (used for reranking) expose a `.usage`
        object, but field names differ slightly between the Responses API
        (input_tokens/output_tokens) and the Completions API
        (prompt_tokens/completion_tokens), so both are checked.
        """
        usage = getattr(response, "usage", None)

        prompt_tokens = None
        completion_tokens = None
        total_tokens = None

        if usage is not None:
            prompt_tokens = (
                getattr(usage, "input_tokens", None)
                if getattr(usage, "input_tokens", None) is not None
                else getattr(usage, "prompt_tokens", None)
            )
            completion_tokens = (
                getattr(usage, "output_tokens", None)
                if getattr(usage, "output_tokens", None) is not None
                else getattr(usage, "completion_tokens", None)
            )
            total_tokens = getattr(usage, "total_tokens", None)

            if total_tokens is None and prompt_tokens is not None and completion_tokens is not None:
                total_tokens = prompt_tokens + completion_tokens

        return {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
        }

    def record_responses_api_call(
        self,
        response: Any,
        elapsed_seconds: float,
        tag: str = "",
    ) -> None:
        usage = self._extract_usage(response)
        self.calls.append({
            "tag": tag,
            "elapsed_seconds": elapsed_seconds,
            **usage,
            "usage_available": usage["total_tokens"] is not None,
        })

    # Alias kept for call-site clarity: reranking calls client.completions.create
    # while generation calls client.responses.create, but the usage shape and
    # recording logic are identical.
    def record_completions_api_call(
        self,
        response: Any,
        elapsed_seconds: float,
        tag: str = "",
    ) -> None:
        self.record_responses_api_call(response=response, elapsed_seconds=elapsed_seconds, tag=tag)

    @staticmethod
    def summarize_calls(calls: List[Dict[str, Any]], name: str = "") -> Dict[str, Any]:
        n_calls = len(calls)
        n_with_usage = sum(1 for c in calls if c.get("usage_available"))

        total_prompt_tokens = sum(c.get("prompt_tokens") or 0 for c in calls)
        total_completion_tokens = sum(c.get("completion_tokens") or 0 for c in calls)
        total_tokens = sum(c.get("total_tokens") or 0 for c in calls)
        total_seconds = sum(c.get("elapsed_seconds") or 0.0 for c in calls)

        by_tag: Dict[str, Dict[str, Any]] = {}
        for c in calls:
            tag = c.get("tag") or "untagged"
            bucket = by_tag.setdefault(tag, {
                "n_calls": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "seconds": 0.0,
            })
            bucket["n_calls"] += 1
            bucket["prompt_tokens"] += c.get("prompt_tokens") or 0
            bucket["completion_tokens"] += c.get("completion_tokens") or 0
            bucket["total_tokens"] += c.get("total_tokens") or 0
            bucket["seconds"] += c.get("elapsed_seconds") or 0.0

        for bucket in by_tag.values():
            bucket["seconds"] = round(bucket["seconds"], 4)

        return {
            "name": name,
            "n_calls": n_calls,
            "n_calls_with_usage_data": n_with_usage,
            "n_calls_missing_usage_data": n_calls - n_with_usage,
            "total_prompt_tokens": total_prompt_tokens,
            "total_completion_tokens": total_completion_tokens,
            "total_tokens": total_tokens,
            "total_wall_clock_seconds": round(total_seconds, 4),
            "avg_seconds_per_call": round(total_seconds / n_calls, 4) if n_calls else 0.0,
            "by_tag": by_tag,
        }

    def summary(self) -> Dict[str, Any]:
        return self.summarize_calls(self.calls, name=self.name)

    def summary_slice(self, start: int, end: Optional[int] = None, name: str = "") -> Dict[str, Any]:
        """Summarize only calls recorded between [start, end) -- e.g. the calls
        made during one reranking mode, when several modes share one tracker."""
        return self.summarize_calls(self.calls[start:end], name=name or self.name)

    def save(self, path: str) -> None:
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)

        with open(path, "w", encoding="utf-8") as f:
            json.dump(
                {"summary": self.summary(), "calls": self.calls},
                f,
                indent=2,
                ensure_ascii=False,
            )


def get_directory_size_bytes(path: str) -> int:
    """Recursively sum file sizes under `path`. Returns 0 if path is a single
    missing file/dir. Works for both a single cache file and a bm25s index dir."""
    if not os.path.exists(path):
        return 0

    if os.path.isfile(path):
        return os.path.getsize(path)

    total = 0
    for root, _dirs, files in os.walk(path):
        for filename in files:
            filepath = os.path.join(root, filename)
            try:
                total += os.path.getsize(filepath)
            except OSError:
                continue

    return total


def bytes_to_mb(n_bytes: int) -> float:
    return round(n_bytes / (1024 ** 2), 4)


# Cache-path attribute names used across the different retriever classes.
# There's no shared interface for "give me your cache files", so this is a
# best-effort probe rather than a proper abstraction.
_INDEX_PATH_ATTRS = [
    "doc_ids_path", "emb_path", "faiss_path",            # dense
    "index_dir",                                          # bm25 (a directory)
    "metadata_emb_path", "code_emb_path",                 # rrf hybrid (metadata+code)
    "metadata_faiss_path", "code_faiss_path",             # rrf hybrid (metadata+code)
]

# Composed retrievers (rrf_dense_sparse, hyde) hold their document-side
# retriever(s) as attributes -- recurse into them too.
_NESTED_RETRIEVER_ATTRS = ["dense_retriever", "sparse_retriever", "doc_retriever"]


def get_index_size_info(searcher: Any, _visited: Optional[set] = None) -> Dict[str, Any]:
    """
    Best-effort disk-size accounting for a retriever's cached index files
    (embeddings .npy, FAISS index, bm25s index directory), for reporting
    index size alongside retrieval effectiveness/efficiency metrics.
    """
    if _visited is None:
        _visited = set()

    files: Dict[str, int] = {}

    def probe(obj: Any) -> None:
        if obj is None or id(obj) in _visited:
            return
        _visited.add(id(obj))

        for attr in _INDEX_PATH_ATTRS:
            path = getattr(obj, attr, None)
            if isinstance(path, str) and path and path not in files:
                files[path] = get_directory_size_bytes(path)

        for attr in _NESTED_RETRIEVER_ATTRS:
            nested = getattr(obj, attr, None)
            if nested is not None:
                probe(nested)

    probe(searcher)

    total_bytes = sum(files.values())

    return {
        "index_files_mb": {path: bytes_to_mb(size) for path, size in files.items()},
        "index_total_mb": bytes_to_mb(total_bytes),
        "index_total_bytes": total_bytes,
    }
