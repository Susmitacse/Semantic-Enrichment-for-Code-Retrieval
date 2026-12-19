"""
Optional helper for flattening generated metadata into compact embedding text.

Use this only if your current dense_retriever has hardcoded old fields and
does not handle new dataset-specific schemas.
"""

from typing import Any, Dict, Iterable, List


TEXT_KEYS = [
    "summary",
    "task",
    "issue",
    "fix",
    "implementation",
    "conversation_intent",
    "code_behavior",
    "api_usage",
    "algorithmic_logic",
]

TAG_KEYS = [
    "algorithm_tags",
    "concept_tags",
    "api_tags",
    "operation_tags",
    "data_structure_tags",
    "error_tags",
    "software_tags",
    "sql_operation_tags",
    "query_variants",
]


def _append_value(parts: List[str], value: Any) -> None:
    if value is None:
        return
    if isinstance(value, str):
        value = value.strip()
        if value:
            parts.append(value)
    elif isinstance(value, list):
        for item in value:
            _append_value(parts, item)
    elif isinstance(value, dict):
        for item in value.values():
            _append_value(parts, item)


def flatten_metadata_for_embedding(metadata: Dict[str, Any]) -> str:
    """
    Compactly flatten common and dataset-specific metadata fields.

    This supports both old schema:
        what_it_does, edge_cases, algorithm_tags, query_variants

    and new schemas:
        summary, api_usage, concept_tags, api_tags, operation_tags, etc.
    """
    parts: List[str] = []

    # Old nested schema
    if isinstance(metadata.get("what_it_does"), dict):
        _append_value(parts, metadata["what_it_does"])

    if isinstance(metadata.get("database_elements"), dict):
        _append_value(parts, metadata["database_elements"])

    if isinstance(metadata.get("input_output"), dict):
        _append_value(parts, metadata["input_output"])

    # Common direct text/tag fields
    for key in TEXT_KEYS + TAG_KEYS + ["edge_cases"]:
        if key in metadata:
            _append_value(parts, metadata[key])

    # De-duplicate while preserving order
    seen = set()
    unique_parts = []
    for part in parts:
        norm = part.lower()
        if norm not in seen:
            seen.add(norm)
            unique_parts.append(part)

    return " ".join(unique_parts)
