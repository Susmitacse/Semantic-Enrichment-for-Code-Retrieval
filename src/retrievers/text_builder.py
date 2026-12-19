import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple
import yaml

WITH_TAGS_SUFFIX = "_with_tags"
NO_QUERIES_SUFFIX = "_no_queries"
QUERY_VARIANTS_FIELD = "query_variants"

# Single-field-group ablation modes: field_<group>_only / field_<group>_plus_code,
# where <group> is a key under the dataset's `field_groups` in
# retrieval_fields.yaml (e.g. field_what_it_does_only).
FIELD_GROUP_MODE_RE = re.compile(r"^field_(?P<group>.+)_(?P<kind>only|plus_code)$")

# Doc2Query modes read from a dedicated doc2query.jsonl file (see
# src/generation/doc2query_runner.py), not from retrieval_fields.yaml -- the
# field/label is fixed rather than dataset-configurable.
DOC2QUERY_FIELD = "doc2query.queries"
DOC2QUERY_LABEL = "Generated Search Queries"


SUPPORTED_RETRIEVAL_MODES = {
    "metadata_only",
    "metadata_only_with_tags",
    "metadata_only_no_queries",
    "metadata_plus_code",
    "metadata_plus_code_with_tags",
    "code_only",
    "rrf_metadata_code",
    "rrf_metadata_tags_code",
    "doc2query_only",
    "doc2query_plus_code",
    "rrf_doc2query_code",
}


def parse_retrieval_mode(retrieval_mode: str) -> Tuple[str, bool, bool]:
    """
    Parse retrieval mode.

    Supported:
    - metadata_only
    - metadata_plus_code
    - code_only
    - metadata_only_with_tags
    - metadata_plus_code_with_tags
    - metadata_only_no_queries (metadata fields minus query_variants)
    - rrf_metadata_code
    - rrf_metadata_tags_code

    Returns:
        (base_mode, include_tags, exclude_query_variants)
    """
    field_group_match = FIELD_GROUP_MODE_RE.match(retrieval_mode)
    if field_group_match:
        kind = field_group_match.group("kind")
        return ("metadata_only" if kind == "only" else "metadata_plus_code"), False, False

    mode = retrieval_mode
    exclude_query_variants = False

    if mode.endswith(NO_QUERIES_SUFFIX):
        exclude_query_variants = True
        mode = mode[: -len(NO_QUERIES_SUFFIX)]

    if mode.endswith(WITH_TAGS_SUFFIX):
        base_mode = mode[: -len(WITH_TAGS_SUFFIX)]
        return base_mode, True, exclude_query_variants

    if mode == "rrf_metadata_tags_code":
        return "rrf_metadata_code", True, exclude_query_variants

    return mode, False, exclude_query_variants


def load_retrieval_field_config(config_path: Optional[str]) -> Dict[str, Any]:
    """
    Load retrieval field config.

    Expected dataset-wise format:

    {
      "apps": {
        "metadata": {
          "include": {
            "what_it_does.high_level": "High Level Implementation"
          },
          "exclude": []
        },
        "tags": {
          "include": {
            "algorithm_tags": "Algorithm Tags"
          },
          "exclude": []
        }
      }
    }

    There is intentionally no default dataset.
    """
    if not config_path:
        return {}

    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Retrieval field config not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_dataset_config(
    retrieval_field_config: Dict[str, Any],
    dataset: str,
) -> Dict[str, Any]:
    dataset_config = retrieval_field_config.get(dataset)

    if dataset_config is None:
        raise KeyError(
            f"No retrieval field config found for dataset='{dataset}'. "
            f"Please add a '{dataset}' entry in configs/retrieval_fields.json."
        )

    if not isinstance(dataset_config, dict):
        raise TypeError(f"Invalid config for dataset='{dataset}'. Expected JSON object.")

    return dataset_config


def _normalise_include(include_obj: Any) -> Dict[str, str]:
    """
    Include can be:
    1. dict: {"field.path": "Human Label"}
    2. list: ["field.path"]

    Dict is recommended because labels are included in encoded text.
    """
    if include_obj is None:
        return {}

    if isinstance(include_obj, dict):
        return {str(k): str(v) for k, v in include_obj.items()}

    if isinstance(include_obj, list):
        return {str(field): str(field) for field in include_obj}

    raise TypeError("include must be either a JSON object or a list.")


def _normalise_exclude(exclude_obj: Any) -> set[str]:
    if exclude_obj is None:
        return set()

    if isinstance(exclude_obj, list):
        return {str(x) for x in exclude_obj}

    raise TypeError("exclude must be a list.")


def get_field_labels_for_mode(
    retrieval_field_config: Dict[str, Any],
    dataset: str,
    retrieval_mode: str,
) -> Tuple[Dict[str, str], Dict[str, Any]]:
    """
    Decide fields based on retrieval mode.

    metadata_only:
        metadata.include - metadata.exclude

    metadata_only_with_tags:
        metadata fields + tag fields

    metadata_plus_code:
        metadata fields, then raw code is appended

    metadata_plus_code_with_tags:
        metadata + tag fields, then raw code is appended

    code_only:
        no metadata or tag fields

    rrf_metadata_code:
        metadata side uses metadata fields only; code side is handled separately

    rrf_metadata_tags_code:
        metadata side uses metadata + tags; code side is handled separately

    metadata_only_no_queries:
        metadata fields minus query_variants

    rrf_doc2query_code:
        metadata side uses the doc2query.queries field only; code side is
        handled separately (see rrf_retriever.py)
    """
    base_mode, include_tags, exclude_query_variants = parse_retrieval_mode(retrieval_mode)

    if base_mode == "code_only":
        return {}, {
            "metadata_fields": [],
            "tag_fields": [],
            "excluded_metadata_fields": [],
            "excluded_tag_fields": [],
        }

    if base_mode in ("doc2query_only", "doc2query_plus_code", "rrf_doc2query_code"):
        # Fixed field/label, not dataset-configurable via retrieval_fields.yaml --
        # the metadata_path for these modes must point at a doc2query.jsonl file
        # (see src/generation/doc2query_runner.py), not enriched_metadata.jsonl.
        return {DOC2QUERY_FIELD: DOC2QUERY_LABEL}, {
            "metadata_fields": [DOC2QUERY_FIELD],
            "tag_fields": [],
            "excluded_metadata_fields": [],
            "excluded_tag_fields": [],
        }

    dataset_config = get_dataset_config(retrieval_field_config, dataset)

    field_group_match = FIELD_GROUP_MODE_RE.match(retrieval_mode)
    if field_group_match:
        return _get_field_group_labels(dataset_config, dataset, field_group_match.group("group"))

    metadata_cfg = dataset_config.get("metadata", {})
    tags_cfg = dataset_config.get("tags", {})

    metadata_include = _normalise_include(metadata_cfg.get("include", {}))
    metadata_exclude = _normalise_exclude(metadata_cfg.get("exclude", []))

    if exclude_query_variants:
        metadata_exclude = metadata_exclude | {QUERY_VARIANTS_FIELD}

    tag_include = _normalise_include(tags_cfg.get("include", {}))
    tag_exclude = _normalise_exclude(tags_cfg.get("exclude", []))

    field_labels: Dict[str, str] = {}

    for field, label in metadata_include.items():
        if field not in metadata_exclude:
            field_labels[field] = label

    if include_tags:
        for field, label in tag_include.items():
            if field not in tag_exclude:
                field_labels[field] = label

    debug_info = {
        "metadata_fields": [
            field for field in metadata_include.keys()
            if field not in metadata_exclude
        ],
        "tag_fields": [
            field for field in tag_include.keys()
            if include_tags and field not in tag_exclude
        ],
        "excluded_metadata_fields": sorted(metadata_exclude),
        "excluded_tag_fields": sorted(tag_exclude),
        "exclude_query_variants": exclude_query_variants,
    }

    return field_labels, debug_info


def _get_field_group_labels(
    dataset_config: Dict[str, Any],
    dataset: str,
    group: str,
) -> Tuple[Dict[str, str], Dict[str, Any]]:
    field_groups = dataset_config.get("field_groups", {})

    if group not in field_groups:
        raise KeyError(
            f"Unknown field group '{group}' for dataset='{dataset}'. "
            f"Available: {sorted(field_groups.keys())}"
        )

    field_labels = _normalise_include(field_groups[group])

    return field_labels, {
        "metadata_fields": list(field_labels.keys()),
        "tag_fields": [],
        "excluded_metadata_fields": [],
        "excluded_tag_fields": [],
        "field_group": group,
    }


def _get_nested_value(obj: Dict[str, Any], field_path: str) -> Any:
    cur: Any = obj

    for part in field_path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]

    return cur


def _value_to_text(value: Any) -> str:
    if value is None:
        return ""

    if isinstance(value, str):
        return value.strip()

    if isinstance(value, list):
        parts = []
        for item in value:
            text = _value_to_text(item)
            if text:
                parts.append(text)
        return "; ".join(parts)

    if isinstance(value, dict):
        parts = []
        for key, sub_value in value.items():
            text = _value_to_text(sub_value)
            if text:
                parts.append(f"{key}: {text}")
        return "; ".join(parts)

    return str(value).strip()


def metadata_to_labeled_text(
    meta_obj: Dict[str, Any],
    field_labels: Dict[str, str],
) -> Tuple[str, List[str], List[str]]:
    """
    Build retrieval text from configured metadata/tag fields only.

    Labels are included in the retrieval text:

    High Level Implementation: ...
    Algorithm Tags: ...
    """
    metadata = meta_obj.get("metadata", {})

    if not isinstance(metadata, dict):
        return "", [], list(field_labels.keys())

    parts: List[str] = []
    used_fields: List[str] = []
    missing_fields: List[str] = []

    for field_path, label in field_labels.items():
        value = _get_nested_value(metadata, field_path)
        text = _value_to_text(value)

        if text:
            parts.append(f"{label}: {text}")
            used_fields.append(field_path)
        else:
            missing_fields.append(field_path)

    return "\n".join(parts).strip(), used_fields, missing_fields


def build_metadata_text(
    meta_obj: Dict[str, Any],
    field_labels: Dict[str, str],
) -> str:
    metadata_text, _, _ = metadata_to_labeled_text(
        meta_obj=meta_obj,
        field_labels=field_labels,
    )
    return metadata_text


def build_code_text(corpus_text: str) -> str:
    return corpus_text.strip()


def build_document_text(
    meta_obj: Dict[str, Any],
    corpus_text: str,
    retrieval_mode: str,
    field_labels: Optional[Dict[str, str]] = None,
) -> str:
    """
    Build a single document representation according to retrieval_mode.

    For RRF, do not use this function for fusion directly.
    RRF uses build_metadata_text(...) and build_code_text(...) separately.
    """
    base_mode, _, _ = parse_retrieval_mode(retrieval_mode)
    code_text = build_code_text(corpus_text)

    if base_mode == "code_only":
        return code_text

    if field_labels is None:
        field_labels = {}

    metadata_text = build_metadata_text(
        meta_obj=meta_obj,
        field_labels=field_labels,
    )

    if base_mode == "metadata_only":
        return metadata_text

    if base_mode == "metadata_plus_code":
        parts = []

        if metadata_text:
            parts.append("Metadata/tag description:\n" + metadata_text)

        if code_text:
            parts.append("Code/document text:\n" + code_text)

        return "\n\n".join(parts).strip()

    if base_mode == "doc2query_only":
        return metadata_text

    if base_mode == "doc2query_plus_code":
        parts = []

        if metadata_text:
            parts.append("Generated search queries:\n" + metadata_text)

        if code_text:
            parts.append("Code/document text:\n" + code_text)

        return "\n\n".join(parts).strip()

    if base_mode == "rrf_metadata_code":
        raise ValueError(
            "RRF mode requires separate metadata and code rankings. "
            "Use rrf_retriever.py instead of build_document_text directly."
        )

    raise ValueError(f"Unknown retrieval_mode: {retrieval_mode}")


def get_retrieval_field_debug(
    meta_obj: Dict[str, Any],
    retrieval_mode: str,
    field_labels: Dict[str, str],
    mode_field_debug: Dict[str, Any],
    preview_chars: int = 700,
) -> Dict[str, Any]:
    base_mode, include_tags, exclude_query_variants = parse_retrieval_mode(retrieval_mode)

    metadata_text, used_fields, missing_fields = metadata_to_labeled_text(
        meta_obj=meta_obj,
        field_labels=field_labels,
    )

    return {
        "retrieval_mode": retrieval_mode,
        "base_mode": base_mode,
        "include_tags": include_tags,
        "exclude_query_variants": exclude_query_variants,
        "configured_metadata_fields": mode_field_debug.get("metadata_fields", []),
        "configured_tag_fields": mode_field_debug.get("tag_fields", []),
        "excluded_metadata_fields": mode_field_debug.get("excluded_metadata_fields", []),
        "excluded_tag_fields": mode_field_debug.get("excluded_tag_fields", []),
        "used_fields": used_fields,
        "missing_or_empty_fields": missing_fields,
        "metadata_text_preview": metadata_text[:preview_chars],
    }
