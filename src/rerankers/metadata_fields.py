"""
Metadata/tag field selection and formatting for the pointwise reranker.

Given a raw metadata record (whatever shape src/generation produced), this
module picks out the fields relevant to a relevance judgment (high-level
description, algorithm/SQL logic, input/output, tags), and renders them as
labeled text sections for the reranker prompt (see prompt_builder.py).
"""

import json
from typing import Any, Dict, Tuple

from src.rerankers.prompt_builder import remove_dataset_task_lines


def normalize_doc_id(doc_id: Any) -> str:
    """Normalize document ids so d8673 and 8673 can match."""
    value = str(doc_id).strip()
    if value.startswith("d") and value[1:].isdigit():
        return value[1:]
    return value


def build_metadata_id_index(metadata_map: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Build a robust metadata index using original keys, normalized keys, and common id fields."""
    index: Dict[str, Dict[str, Any]] = {}
    id_fields = ["id", "_id", "doc_id", "document_id", "corpus_id", "pid", "docid"]

    for key, obj in metadata_map.items():
        if not isinstance(obj, dict):
            continue

        candidate_ids = [str(key), normalize_doc_id(key)]

        for field in id_fields:
            if field in obj and obj[field] not in [None, ""]:
                candidate_ids.append(str(obj[field]))
                candidate_ids.append(normalize_doc_id(obj[field]))

        for nested_key in ["metadata", "meta"]:
            nested_obj = obj.get(nested_key)
            if isinstance(nested_obj, dict):
                for field in id_fields:
                    if field in nested_obj and nested_obj[field] not in [None, ""]:
                        candidate_ids.append(str(nested_obj[field]))
                        candidate_ids.append(normalize_doc_id(nested_obj[field]))

        for candidate_id in candidate_ids:
            if candidate_id not in [None, ""]:
                index[str(candidate_id)] = obj

    return index


def get_metadata_for_doc_id(metadata_map: Dict[str, Dict[str, Any]], doc_id: str) -> Dict[str, Any]:
    """Fetch metadata using exact, normalized, and d-prefixed ids."""
    candidates = [str(doc_id), normalize_doc_id(doc_id)]

    if str(doc_id).startswith("d"):
        candidates.append(str(doc_id)[1:])
    else:
        candidates.append(f"d{doc_id}")

    for candidate_id in candidates:
        if candidate_id in metadata_map:
            return metadata_map[candidate_id]

    return {}


def unwrap_metadata_object(meta_obj: Dict[str, Any]) -> Dict[str, Any]:
    """Return the object where generated metadata fields live."""
    if not isinstance(meta_obj, dict):
        return {}

    generated_keys = [
        "what_it_does",
        "edge_cases",
        "query_variants",
        "input_output",
        "algorithm_tags",
        "concept_tags",
        "api_tags",
        "operation_tags",
        "data_structure_tags",
        "software_tags",
        "error_tags",
        "library_framework_tags",
    ]

    if any(key in meta_obj for key in generated_keys):
        return meta_obj

    for wrapper_key in ["metadata", "meta", "generated_metadata", "enriched_metadata"]:
        nested = meta_obj.get(wrapper_key)
        if isinstance(nested, dict):
            return nested

    return meta_obj


def value_to_text(value: Any) -> str:
    if value in [None, "", [], {}]:
        return ""
    if isinstance(value, list):
        return ", ".join(str(item) for item in value if item not in [None, ""])
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


ORIGINAL_OR_NON_METADATA_KEYS = {
    "id",
    "_id",
    "doc_id",
    "document_id",
    "corpus_id",
    "pid",
    "docid",
    "text",
    "doc",
    "document",
    "content",
    "code",
    "body",
    "question",
    "answer",
    "accepted_answer",
    "title",
    "original_doc",
    "original_document",
    "original_text",
    "original_code",
    "original_question",
    "original_answer",
    "corpus_text",
    "raw_text",
    "raw_code",
    "dataset",
    "dataset_name",
    "task_type",
    "task type",
    "task",
}

METADATA_WRAPPER_KEYS = {"metadata", "meta", "generated_metadata", "enriched_metadata"}


def pretty_field_name(field_name: str) -> str:
    special_names = {
        "api_tags": "API Tags",
        "library_framework_tags": "Library/Framework Tags",
        "data_structure_tags": "Data Structure Tags",
        "software_tags": "Software Tags",
        "error_tags": "Error Tags",
        "algorithm_tags": "Algorithm Tags",
        "concept_tags": "Concept Tags",
        "operation_tags": "Operation Tags",
        "what_it_does.high_level": "High Level Functionality",
        "what_it_does.implementation_level": "Implementation Details",
        "what_it_does.algorithm_level": "Algorithmic Description",
        "input_output.input_format": "Input Format",
        "input_output.output_format": "Output Format",
        "input_output.examples": "Input Output Examples",
        "sql_logic": "SQL Logic",
        "result_description": "Result Description",
        "table_names": "Tables",
        "tables": "Tables",
        "column_names": "Columns",
        "columns": "Columns",
        "sql_operations": "SQL Operations",
        "operations": "Operations",
        "edge_cases": "Edge Cases",
        "query_variants": "Possible Search Queries",
        "summary": "Summary",
        "issue": "Issue",
        "fix": "Fix",
    }
    if field_name in special_names:
        return special_names[field_name]

    for key, value in special_names.items():
        if field_name.endswith("." + key):
            return value

    return field_name.replace(".", " ").replace("_", " ").title()


def get_generated_metadata_source(meta_obj: Dict[str, Any]) -> Dict[str, Any]:
    """
    Return generated metadata/tag fields.

    Rule later:
      field name contains 'tag' -> tags
      otherwise -> metadata
    """
    if not isinstance(meta_obj, dict):
        return {}

    obj = unwrap_metadata_object(meta_obj)
    source: Dict[str, Any] = {}

    for wrapper_key in METADATA_WRAPPER_KEYS:
        nested = meta_obj.get(wrapper_key)
        if isinstance(nested, dict):
            for key, value in nested.items():
                if key not in ORIGINAL_OR_NON_METADATA_KEYS and value not in [None, "", [], {}]:
                    source[key] = value

    for key, value in obj.items():
        if key in METADATA_WRAPPER_KEYS:
            continue
        if key in ORIGINAL_OR_NON_METADATA_KEYS:
            continue
        if value in [None, "", [], {}]:
            continue
        source[key] = value

    return source


def flatten_fields(obj: Any, prefix: str = "") -> Dict[str, Any]:
    flattened: Dict[str, Any] = {}

    if not isinstance(obj, dict):
        if prefix and obj not in [None, "", [], {}]:
            flattened[prefix] = obj
        return flattened

    for key, value in obj.items():
        key_text = str(key)
        field_path = f"{prefix}.{key_text}" if prefix else key_text

        if value in [None, "", [], {}]:
            continue

        if isinstance(value, dict):
            flattened.update(flatten_fields(value, field_path))
        else:
            flattened[field_path] = value

    return flattened


# ---------------------------------------------------------------------
# Reranker-specific metadata selection
# ---------------------------------------------------------------------
# The reranker should receive concise, task-relevant metadata only.
# We remove generated query variants/search queries because they can
# overfit to lexical query overlap and hurt fine-grained relevance judgment.
#
# APPS/programming-style relevant metadata:
#   - high_level
#   - implementation_level
#   - algorithm_level
#   - input_format
#   - output_format
#
# SQL relevant metadata:
#   - high_level
#   - sql_logic
#   - result_description
#
# Tags/concepts are kept only in code_metadata_tags mode.
# Query variants are never included.

RELEVANT_METADATA_SUFFIXES = {
    # APPS / programming tasks
    "high_level",
    "implementation_level",
    "algorithm_level",
    "input_format",
    "output_format",

    # Text2SQL / SQL tasks
    "sql_logic",
    "result_description",
}

RELEVANT_TAG_SUFFIXES = {
    # programming/code tags
    "algorithm_tags",
    "concept_tags",
    "api_tags",
    "operation_tags",
    "data_structure_tags",
    "software_tags",
    "error_tags",
    "library_framework_tags",
    "tags",

    # SQL schema/operation tags
    "table_names",
    "tables",
    "column_names",
    "columns",
    "sql_operations",
    "operations",
    "keywords",
}

QUERY_STYLE_SUFFIXES = {
    "query_variants",
    "possible_search_queries",
    "search_queries",
    "user_queries",
    "generated_queries",
    "natural_language_queries",
    "nl_queries",
}


def normalize_field_path(field_path: str) -> str:
    return str(field_path).strip().lower().replace(" ", "_")


def field_matches_suffix(field_path: str, allowed_suffixes: set) -> bool:
    normalized = normalize_field_path(field_path)
    parts = normalized.split(".")
    return any(part in allowed_suffixes for part in parts) or any(
        normalized.endswith("." + suffix) for suffix in allowed_suffixes
    )


def is_query_style_field(field_path: str) -> bool:
    normalized = normalize_field_path(field_path)
    parts = normalized.split(".")
    return any(part in QUERY_STYLE_SUFFIXES for part in parts) or any(
        normalized.endswith("." + suffix) for suffix in QUERY_STYLE_SUFFIXES
    )


def split_metadata_and_tags(meta_obj: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Split generated fields into concise metadata and tags for reranking.

    This intentionally keeps only fields that are useful for relevance judgment:
      - APPS/programming: high-level, implementation, algorithm, input/output format
      - SQL: high-level, SQL logic, result description
      - Tags/schema/operation fields only when the mode asks for tags

    It removes query variants/search-query metadata because these are often
    too close to the user query and may bias the reranker toward lexical overlap.
    """
    source = get_generated_metadata_source(meta_obj)
    flattened = flatten_fields(source)

    metadata_fields: Dict[str, Any] = {}
    tag_fields: Dict[str, Any] = {}

    for field_path, value in flattened.items():
        if value in [None, "", [], {}]:
            continue

        if is_query_style_field(field_path):
            continue

        if field_matches_suffix(field_path, RELEVANT_METADATA_SUFFIXES):
            metadata_fields[field_path] = value
            continue

        if field_matches_suffix(field_path, RELEVANT_TAG_SUFFIXES):
            tag_fields[field_path] = value
            continue

        # Conservative fallback:
        # If the field name contains "tag", keep it as tag evidence.
        # Do not keep arbitrary non-whitelisted metadata fields.
        if "tag" in normalize_field_path(field_path):
            tag_fields[field_path] = value

    return metadata_fields, tag_fields


def dict_fields_to_text(fields: Dict[str, Any]) -> str:
    lines = []
    for field_path, value in fields.items():
        text = value_to_text(value)
        if text:
            lines.append(f"{pretty_field_name(field_path)}: {text}")
    return remove_dataset_task_lines("\n".join(lines))


def metadata_to_text(meta_obj: Dict[str, Any], dataset_prompt_config: Dict[str, Any]) -> str:
    # dataset_prompt_config is retained for compatibility.
    if not meta_obj:
        return ""
    metadata_fields, _ = split_metadata_and_tags(meta_obj)
    return dict_fields_to_text(metadata_fields)


def tags_to_text(meta_obj: Dict[str, Any], dataset_prompt_config: Dict[str, Any]) -> str:
    # dataset_prompt_config is retained for compatibility.
    if not meta_obj:
        return ""
    _, tag_fields = split_metadata_and_tags(meta_obj)
    return dict_fields_to_text(tag_fields)
