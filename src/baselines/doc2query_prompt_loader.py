"""
Prompt template loader for Doc2Query-style pseudo-query generation.

Mirrors src/prompts/generation/prompt_loader.py, but points at
prompts/doc2query/<task_type>/<dataset>.txt instead of prompts/metadata/...

These prompts are intentionally separate from the metadata-generation prompts:
metadata generation asks for many fields at once (and query_variants ends up short
as a result), while doc2query generation asks for nothing but detailed,
user-query-like search queries.
"""

from pathlib import Path
from typing import Optional


def _project_root() -> Path:
    # This file is expected at src/prompts/generation/doc2query_prompt_loader.py.
    # parents[2] should be the repository root.
    return Path(__file__).resolve().parents[2]


PROMPT_DIR = _project_root() / "prompts" / "doc2query"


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
            f"No doc2query prompt available for dataset={dataset!r}, task_type={task_type!r}. "
            f"Doc2Query generation is currently only wired up for apps and "
            f"synthetic-text2sql."
        )

    prompt_path = PROMPT_DIR / rel_path

    if not prompt_path.exists():
        raise FileNotFoundError(
            f"Doc2Query prompt file not found: {prompt_path}\n"
            f"dataset={dataset!r}, task_type={task_type!r}, rel_path={rel_path!r}"
        )

    return prompt_path


def load_prompt_template(dataset: Optional[str] = None, task_type: Optional[str] = None) -> str:
    return get_prompt_path(dataset=dataset, task_type=task_type).read_text(encoding="utf-8")


def build_doc2query_generation_prompt(
    doc_text: str,
    task_type: str = "text_to_code",
    dataset: Optional[str] = None,
) -> str:
    template = load_prompt_template(dataset=dataset, task_type=task_type)

    return template.format(
        doc_text=doc_text,
        dataset=dataset or "",
        task_type=task_type or "",
    )
