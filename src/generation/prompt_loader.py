"""
Prompt template loader for document-side metadata generation.

Expected project layout:

my_methods/
├── prompts/
│   └── metadata/
│       ├── text_to_code/
│       ├── text_to_sql/
│       ├── code_to_code/
│       └── hybrid_code/
└── src/
    └── prompts/
        └── generation/
            ├── metadata_prompts.py
            └── prompt_loader.py

The loader keeps prompts in plain-text files and selects the right prompt
using dataset aliases and task_type.
"""

from pathlib import Path
from typing import Optional


def _project_root() -> Path:
    # This file is expected at src/prompts/generation/prompt_loader.py.
    # parents[2] should be the repository root: my_methods/
    return Path(__file__).resolve().parents[2]


PROMPT_DIR = _project_root() / "prompts" / "metadata"


def normalize_name(name: Optional[str]) -> str:
    if name is None:
        return ""
    return str(name).lower().replace("_", "").replace("-", "").replace(" ", "")


DATASET_PROMPT_MAP = {
    # text-to-code / competitive programming
    "apps": "text_to_code/apps.txt",
    "appsretrieval": "text_to_code/apps.txt",

    # text-to-SQL
    "synthetictext2sql": "text_to_sql/synthetic_text2sql.txt",
    "synthetictexttosql": "text_to_sql/synthetic_text2sql.txt",
    "synthetictextsql": "text_to_sql/synthetic_text2sql.txt",
    "text2sql": "text_to_sql/synthetic_text2sql.txt",
    "spider": "text_to_sql/synthetic_text2sql.txt",

    # code-to-code
    "codetransoceandl": "code_to_code/codetrans_dl.txt",
    "codetransdl": "code_to_code/codetrans_dl.txt",
    "codetransdlretrieval": "code_to_code/codetrans_dl.txt",

    "codetransoceancontest": "code_to_code/codetrans_contest.txt",
    "codetranscontest": "code_to_code/codetrans_contest.txt",
    "codetranscontestretrieval": "code_to_code/codetrans_contest.txt",

    # hybrid
    "stackoverflowqa": "hybrid_code/stackoverflowqa.txt",
    "codefeedbackst": "hybrid_code/codefeedback_st.txt",
    "codefeedbackmt": "hybrid_code/codefeedback_mt.txt",
}


TASK_TYPE_DEFAULT_PROMPT_MAP = {
    "text_to_code": "text_to_code/apps.txt",
    "text_to_sql": "text_to_sql/synthetic_text2sql.txt",
    "code_to_code": "code_to_code/codetrans_contest.txt",
    "hybrid_code": "hybrid_code/codefeedback_st.txt",
    "text_qa": "hybrid_code/stackoverflowqa.txt",
}


def get_prompt_path(dataset: Optional[str] = None, task_type: Optional[str] = None) -> Path:
    dataset_key = normalize_name(dataset)
    task_key = str(task_type or "").lower().strip()

    rel_path = DATASET_PROMPT_MAP.get(dataset_key)

    if rel_path is None:
        rel_path = TASK_TYPE_DEFAULT_PROMPT_MAP.get(task_key, "text_to_code/apps.txt")

    prompt_path = PROMPT_DIR / rel_path

    if not prompt_path.exists():
        raise FileNotFoundError(
            f"Prompt file not found: {prompt_path}\n"
            f"dataset={dataset!r}, task_type={task_type!r}, rel_path={rel_path!r}"
        )

    return prompt_path


def load_prompt_template(dataset: Optional[str] = None, task_type: Optional[str] = None) -> str:
    return get_prompt_path(dataset=dataset, task_type=task_type).read_text(encoding="utf-8")


def build_prompt_from_template(
    doc_text: str,
    task_type: str = "text_to_code",
    dataset: Optional[str] = None,
) -> str:
    template = load_prompt_template(dataset=dataset, task_type=task_type)

    # Prompt files use doubled JSON braces {{ ... }} and a single {doc_text} placeholder.
    return template.format(
        doc_text=doc_text,
        dataset=dataset or "",
        task_type=task_type or "",
    )
