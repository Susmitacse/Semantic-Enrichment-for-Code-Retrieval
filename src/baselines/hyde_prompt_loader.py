"""
Prompt template loader for HyDE (Hypothetical Document Embeddings) generation.

Mirrors doc2query_prompt_loader.py, but:
  - points at prompts/hyde/<task_type>/<dataset>.txt
  - the placeholder is {query_text} (a search query), not {doc_text} (a corpus doc),
    since HyDE generation runs on the query side.
"""

from pathlib import Path
from typing import Optional


def _project_root() -> Path:
    # This file is expected at src/prompts/generation/hyde_prompt_loader.py.
    return Path(__file__).resolve().parents[2]


PROMPT_DIR = _project_root() / "prompts" / "hyde"


def normalize_name(name: Optional[str]) -> str:
    if name is None:
        return ""
    return str(name).lower().replace("_", "").replace("-", "").replace(" ", "")


DATASET_PROMPT_MAP = {
    "apps": "text_to_code/apps.txt",
    "appsretrieval": "text_to_code/apps.txt",

    "synthetictext2sql": "text_to_sql/synthetic_text2sql.txt",
    "synthetictexttosql": "text_to_sql/synthetic_text2sql.txt",
    "synthetictextsql": "text_to_sql/synthetic_text2sql.txt",
    "text2sql": "text_to_sql/synthetic_text2sql.txt",
    "spider": "text_to_sql/synthetic_text2sql.txt",
}


TASK_TYPE_DEFAULT_PROMPT_MAP = {
    "text_to_code": "text_to_code/apps.txt",
    "text_to_sql": "text_to_sql/synthetic_text2sql.txt",
}


def get_prompt_path(dataset: Optional[str] = None, task_type: Optional[str] = None) -> Path:
    dataset_key = normalize_name(dataset)
    task_key = str(task_type or "").lower().strip()

    rel_path = DATASET_PROMPT_MAP.get(dataset_key)

    if rel_path is None:
        rel_path = TASK_TYPE_DEFAULT_PROMPT_MAP.get(task_key)

    if rel_path is None:
        raise ValueError(
            f"No HyDE prompt available for dataset={dataset!r}, task_type={task_type!r}. "
            f"HyDE generation is currently only wired up for apps and "
            f"synthetic-text2sql."
        )

    prompt_path = PROMPT_DIR / rel_path

    if not prompt_path.exists():
        raise FileNotFoundError(
            f"HyDE prompt file not found: {prompt_path}\n"
            f"dataset={dataset!r}, task_type={task_type!r}, rel_path={rel_path!r}"
        )

    return prompt_path


def load_prompt_template(dataset: Optional[str] = None, task_type: Optional[str] = None) -> str:
    return get_prompt_path(dataset=dataset, task_type=task_type).read_text(encoding="utf-8")


def build_hyde_generation_prompt(
    query_text: str,
    task_type: str = "text_to_code",
    dataset: Optional[str] = None,
) -> str:
    template = load_prompt_template(dataset=dataset, task_type=task_type)

    return template.format(
        query_text=query_text,
        dataset=dataset or "",
        task_type=task_type or "",
    )
