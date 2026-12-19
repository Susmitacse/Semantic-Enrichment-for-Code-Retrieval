import json
from typing import Any, Dict

from src.generation.metadata_schema import default_metadata, normalize_metadata


def extract_first_json_object(text: str) -> Dict[str, Any]:
    text = text.strip()
    text = text.replace("```json", "").replace("```", "").strip()

    decoder = json.JSONDecoder()

    for i, ch in enumerate(text):
        if ch == "{":
            try:
                obj, _ = decoder.raw_decode(text[i:])
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                continue

    raise ValueError("No valid JSON object found")


def safe_json_parse(text: str) -> Dict[str, Any]:
    try:
        obj = extract_first_json_object(text)
    except Exception:
        return default_metadata(text)

    return normalize_metadata(obj)
