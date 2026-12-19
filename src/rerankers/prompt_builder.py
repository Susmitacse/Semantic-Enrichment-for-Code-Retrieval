"""
Pointwise yes/no reranking prompt construction and token-budget truncation.

Prompt templates live in prompts/reranking/<mode>.txt (not hardcoded here),
matching the convention used for metadata/doc2query/HyDE generation prompts.

Truncation policy:
  1. Keep QUERY and the answer instruction fixed.
  2. If needed, first remove query-style/user-query metadata lines.
  3. If still too long, truncate METADATA.
  4. If still too long, truncate TAGS.
  5. If still too long, truncate DOCUMENT/code as the final fallback.
  6. Do not skip any candidate and do not assign fallback scores.
"""

import re
from pathlib import Path
from typing import Any, Dict, Tuple

from transformers import AutoTokenizer


def _project_root() -> Path:
    # This file is at src/rerankers/prompt_builder.py; parents[2] is the repo root.
    return Path(__file__).resolve().parents[2]


PROMPT_DIR = _project_root() / "prompts" / "reranking"

_TEMPLATE_FILES = {
    "code_only": "code_only.txt",
    "code_metadata": "code_metadata.txt",
    "code_metadata_tags": "code_metadata_tags.txt",
}

_template_cache: Dict[str, str] = {}


def _load_template(mode: str) -> str:
    if mode not in _TEMPLATE_FILES:
        raise ValueError(f"Unknown mode: {mode}")

    if mode not in _template_cache:
        path = PROMPT_DIR / _TEMPLATE_FILES[mode]
        if not path.exists():
            raise FileNotFoundError(f"Reranking prompt template not found: {path}")
        _template_cache[mode] = path.read_text(encoding="utf-8")

    return _template_cache[mode]


def remove_dataset_task_lines(text: str) -> str:
    """Remove Dataset/Task Type information from prompt section text."""
    if not text:
        return ""

    cleaned_lines = []
    for line in str(text).splitlines():
        stripped = line.strip()
        lowered = stripped.lower()
        normalized = re.sub(r"^[\-*#>\s`_]+", "", lowered)
        normalized = normalized.replace("**", "").strip()

        if re.match(r"^dataset\s*:", normalized):
            continue
        if re.match(r"^task\s*type\s*:", normalized):
            continue

        line = re.sub(r"\bDataset\s*:\s*[^\n|;,]+[|;,]?\s*", "", line, flags=re.IGNORECASE)
        line = re.sub(r"\bTask\s*Type\s*:\s*[^\n|;,]+[|;,]?\s*", "", line, flags=re.IGNORECASE)

        if line.strip():
            cleaned_lines.append(line)

    return "\n".join(cleaned_lines).strip()


def build_yes_no_prompt(
    query: str,
    candidate_text: str,
    metadata_text: str,
    tags_text: str,
    mode: str,
) -> str:
    """
    Build a simple pointwise yes/no relevance judgment prompt.

    Modes (templates in prompts/reranking/<mode>.txt):
      code_only:
        QUERY + DOCUMENT

      code_metadata:
        QUERY + DOCUMENT + METADATA

      code_metadata_tags:
        QUERY + DOCUMENT + METADATA + TAGS
    """
    candidate_text = remove_dataset_task_lines(candidate_text)
    metadata_text = remove_dataset_task_lines(metadata_text)
    tags_text = remove_dataset_task_lines(tags_text)

    template = _load_template(mode)

    return template.format(
        query=query,
        document=candidate_text,
        metadata=metadata_text,
        tags=tags_text,
    )


def count_tokens(tokenizer: AutoTokenizer, text: str) -> int:
    return len(tokenizer(text, add_special_tokens=False, return_tensors=None)["input_ids"])


def truncate_text_to_token_budget(
    tokenizer: AutoTokenizer,
    text: str,
    max_tokens: int,
) -> Tuple[str, int, int, bool]:
    """
    Generic token truncation helper.

    Kept for compatibility, but in this script it should only be used for
    auxiliary text such as metadata/tags, not DOCUMENT/code.
    """
    token_ids = tokenizer(text, add_special_tokens=False, return_tensors=None)["input_ids"]
    original_tokens = len(token_ids)

    if original_tokens <= max_tokens:
        return text, original_tokens, original_tokens, False
    if max_tokens <= 0:
        return "", original_tokens, 0, True

    kept_ids = token_ids[:max_tokens]
    kept_text = tokenizer.decode(kept_ids, skip_special_tokens=True)
    return kept_text, original_tokens, len(kept_ids), True


def remove_query_style_metadata_lines(text: str) -> str:
    """
    Remove query-style/user-query metadata before token truncation.

    This removes lines containing fields such as:
      - Possible Search Queries
      - Query Variants
      - Query-style metadata
      - Search Queries
      - User Queries
      - Generated Queries
    """
    if not text:
        return ""

    remove_markers = [
        "possible search queries",
        "query variants",
        "query-style metadata",
        "query style metadata",
        "search queries",
        "user queries",
        "generated queries",
    ]

    kept_lines = []
    for line in str(text).splitlines():
        lowered = line.lower().strip()
        if any(marker in lowered for marker in remove_markers):
            continue
        kept_lines.append(line)

    return "\n".join(kept_lines).strip()


def truncate_auxiliary_text_to_token_budget(
    tokenizer: AutoTokenizer,
    text: str,
    max_tokens: int,
) -> Tuple[str, int, int, bool]:
    """
    Truncate auxiliary text only.

    Use this for METADATA/TAGS, never for DOCUMENT/code.
    """
    return truncate_text_to_token_budget(
        tokenizer=tokenizer,
        text=text,
        max_tokens=max_tokens,
    )


def build_yes_no_prompt_with_document_budget(
    query: str,
    candidate_text: str,
    metadata_text: str,
    tags_text: str,
    tokenizer: AutoTokenizer,
    max_input_tokens: int,
    mode: str,
    safety_margin_tokens: int = 32,
) -> Tuple[str, Dict[str, Any]]:
    """
    Build final prompt within max_input_tokens.

    Truncation policy:
      1. Keep QUERY and the answer instruction fixed.
      2. First remove query-style/user-query metadata from METADATA.
      3. Then truncate METADATA if needed.
      4. Then truncate TAGS if needed.
      5. Then truncate DOCUMENT/code only if still needed.
      6. Never skip candidates and never assign fallback scores here.
    """
    candidate_text = remove_dataset_task_lines(candidate_text)
    metadata_text = remove_dataset_task_lines(metadata_text)
    tags_text = remove_dataset_task_lines(tags_text)

    original_document_tokens = count_tokens(tokenizer, candidate_text)
    original_metadata_tokens = count_tokens(tokenizer, metadata_text)
    original_tags_tokens = count_tokens(tokenizer, tags_text)

    full_prompt = build_yes_no_prompt(
        query=query,
        candidate_text=candidate_text,
        metadata_text=metadata_text,
        tags_text=tags_text,
        mode=mode,
    )
    full_prompt_tokens = count_tokens(tokenizer, full_prompt)

    info: Dict[str, Any] = {
        "prompt_truncated": False,
        "document_truncated": False,
        "metadata_truncated": False,
        "tags_truncated": False,
        "query_style_metadata_removed": False,
        "full_prompt_tokens_before_truncation": full_prompt_tokens,
        "final_prompt_tokens": full_prompt_tokens,
        "document_tokens_before_truncation": original_document_tokens,
        "document_tokens_after_truncation": original_document_tokens,
        "metadata_tokens_before_truncation": original_metadata_tokens,
        "metadata_tokens_after_truncation": original_metadata_tokens,
        "tags_tokens_before_truncation": original_tags_tokens,
        "tags_tokens_after_truncation": original_tags_tokens,
        "metadata_token_budget": None,
        "tags_token_budget": None,
        "document_token_budget": None,
    }

    if full_prompt_tokens <= max_input_tokens:
        return full_prompt, info

    prompt = full_prompt
    prompt_tokens = full_prompt_tokens
    info["prompt_truncated"] = True

    # ------------------------------------------------------------
    # Step 1: remove query-style/user-query metadata first
    # ------------------------------------------------------------
    if mode in {"code_metadata", "code_metadata_tags"} and metadata_text:
        cleaned_metadata_text = remove_query_style_metadata_lines(metadata_text)

        if cleaned_metadata_text != metadata_text:
            metadata_text = cleaned_metadata_text
            prompt = build_yes_no_prompt(
                query=query,
                candidate_text=candidate_text,
                metadata_text=metadata_text,
                tags_text=tags_text,
                mode=mode,
            )
            prompt_tokens = count_tokens(tokenizer, prompt)

            info.update(
                {
                    "query_style_metadata_removed": True,
                    "final_prompt_tokens": prompt_tokens,
                    "metadata_tokens_after_truncation": count_tokens(tokenizer, metadata_text),
                }
            )

            if prompt_tokens <= max_input_tokens:
                return prompt, info

    # ------------------------------------------------------------
    # Step 2: truncate METADATA first
    # ------------------------------------------------------------
    if mode in {"code_metadata", "code_metadata_tags"} and metadata_text:
        prompt_without_metadata = build_yes_no_prompt(
            query=query,
            candidate_text=candidate_text,
            metadata_text="",
            tags_text=tags_text,
            mode=mode,
        )

        fixed_tokens_without_metadata = count_tokens(tokenizer, prompt_without_metadata)
        metadata_budget = max(max_input_tokens - fixed_tokens_without_metadata - safety_margin_tokens, 0)

        truncated_metadata, original_metadata_tokens_step, kept_metadata_tokens, metadata_truncated = (
            truncate_auxiliary_text_to_token_budget(
                tokenizer=tokenizer,
                text=metadata_text,
                max_tokens=metadata_budget,
            )
        )

        metadata_text = truncated_metadata

        prompt = build_yes_no_prompt(
            query=query,
            candidate_text=candidate_text,
            metadata_text=metadata_text,
            tags_text=tags_text,
            mode=mode,
        )
        prompt_tokens = count_tokens(tokenizer, prompt)

        info.update(
            {
                "metadata_truncated": metadata_truncated,
                "final_prompt_tokens": prompt_tokens,
                "metadata_tokens_before_truncation": original_metadata_tokens_step,
                "metadata_tokens_after_truncation": kept_metadata_tokens,
                "metadata_token_budget": metadata_budget,
            }
        )

        if prompt_tokens <= max_input_tokens:
            return prompt, info

    # ------------------------------------------------------------
    # Step 3: truncate TAGS if still too long
    # ------------------------------------------------------------
    if mode == "code_metadata_tags" and tags_text:
        prompt_without_tags = build_yes_no_prompt(
            query=query,
            candidate_text=candidate_text,
            metadata_text=metadata_text,
            tags_text="",
            mode=mode,
        )

        fixed_tokens_without_tags = count_tokens(tokenizer, prompt_without_tags)
        tags_budget = max(max_input_tokens - fixed_tokens_without_tags - safety_margin_tokens, 0)

        truncated_tags, original_tag_tokens_step, kept_tag_tokens, tags_truncated = (
            truncate_auxiliary_text_to_token_budget(
                tokenizer=tokenizer,
                text=tags_text,
                max_tokens=tags_budget,
            )
        )

        tags_text = truncated_tags

        prompt = build_yes_no_prompt(
            query=query,
            candidate_text=candidate_text,
            metadata_text=metadata_text,
            tags_text=tags_text,
            mode=mode,
        )
        prompt_tokens = count_tokens(tokenizer, prompt)

        info.update(
            {
                "tags_truncated": tags_truncated,
                "final_prompt_tokens": prompt_tokens,
                "tags_tokens_before_truncation": original_tag_tokens_step,
                "tags_tokens_after_truncation": kept_tag_tokens,
                "tags_token_budget": tags_budget,
            }
        )

        if prompt_tokens <= max_input_tokens:
            return prompt, info

    # ------------------------------------------------------------
    # Step 4: truncate DOCUMENT/code as the final fallback
    # ------------------------------------------------------------
    prompt_without_document = build_yes_no_prompt(
        query=query,
        candidate_text="",
        metadata_text=metadata_text,
        tags_text=tags_text,
        mode=mode,
    )

    fixed_tokens_without_document = count_tokens(tokenizer, prompt_without_document)
    document_budget = max(max_input_tokens - fixed_tokens_without_document - safety_margin_tokens, 0)

    truncated_document, original_doc_tokens_step, kept_doc_tokens, document_truncated = (
        truncate_text_to_token_budget(
            tokenizer=tokenizer,
            text=candidate_text,
            max_tokens=document_budget,
        )
    )

    candidate_text = truncated_document

    prompt = build_yes_no_prompt(
        query=query,
        candidate_text=candidate_text,
        metadata_text=metadata_text,
        tags_text=tags_text,
        mode=mode,
    )
    prompt_tokens = count_tokens(tokenizer, prompt)

    # Safety loop in case tokenizer decoding or prompt wrapper still leaves overflow.
    while prompt_tokens > max_input_tokens and document_budget > 0:
        overflow = prompt_tokens - max_input_tokens
        document_budget = max(document_budget - overflow - safety_margin_tokens, 0)

        truncated_document, original_doc_tokens_step, kept_doc_tokens, document_truncated = (
            truncate_text_to_token_budget(
                tokenizer=tokenizer,
                text=candidate_text,
                max_tokens=document_budget,
            )
        )

        candidate_text = truncated_document

        prompt = build_yes_no_prompt(
            query=query,
            candidate_text=candidate_text,
            metadata_text=metadata_text,
            tags_text=tags_text,
            mode=mode,
        )
        prompt_tokens = count_tokens(tokenizer, prompt)

    info.update(
        {
            "document_truncated": document_truncated,
            "final_prompt_tokens": prompt_tokens,
            "document_tokens_before_truncation": original_doc_tokens_step,
            "document_tokens_after_truncation": kept_doc_tokens,
            "document_token_budget": document_budget,
        }
    )

    if prompt_tokens <= max_input_tokens:
        return prompt, info

    # This should rarely happen, but it protects the run from tokenizer edge cases.
    raise ValueError(
        "Prompt is still longer than max_input_tokens even after truncating metadata, tags, "
        "and document/code. "
        f"final_prompt_tokens={prompt_tokens}, max_input_tokens={max_input_tokens}, "
        f"document_token_budget={document_budget}. "
        "Increase --max_input_tokens or reduce the prompt template length."
    )
