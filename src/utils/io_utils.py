import json
import os
from typing import Any, Dict


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def load_metadata_jsonl(path: str) -> Dict[str, dict]:
    metadata_by_doc_id: Dict[str, dict] = {}

    with open(path, "r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue

            obj = json.loads(line)

            if "doc_id" not in obj:
                raise KeyError(
                    f"Missing 'doc_id' in metadata JSONL at line {line_number}: {path}"
                )

            metadata_by_doc_id[obj["doc_id"]] = obj

    return metadata_by_doc_id

def load_json(path: str):
    import json

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def save_json(obj: Any, path: str) -> None:
    parent = os.path.dirname(path)
    if parent:
        ensure_dir(parent)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
