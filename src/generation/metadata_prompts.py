"""
Metadata generation prompts for COIR datasets.

This file is intentionally thin. Dataset-specific prompt text lives in:

    prompts/metadata/<task_type>/<dataset>.txt

The public function name is preserved so the existing metadata generation
pipeline can keep calling build_metadata_generation_prompt(...).
"""

from typing import Optional

from src.generation.prompt_loader import build_prompt_from_template


def build_metadata_generation_prompt(
    doc_text: str,
    task_type: str = "text_to_code",
    dataset: Optional[str] = None,
) -> str:
    """
    Build a document-side metadata generation prompt.

    Args:
        doc_text: Corpus document/code/SQL text. This should be the document side,
            not the query side.
        task_type: One of text_to_code, text_to_sql, code_to_code, hybrid_code, text_qa.
        dataset: Dataset/task name or alias, e.g. APPS, codetrans-dl,
            CodeTransOceanDL, codefeedback-mt.

    Returns:
        Fully formatted prompt string.
    """
    return build_prompt_from_template(
        doc_text=doc_text,
        task_type=task_type,
        dataset=dataset,
    )
