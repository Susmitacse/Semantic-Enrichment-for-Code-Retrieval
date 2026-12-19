"""
COIR dataset alias utilities.

Use these aliases when user-facing/MTEB-style dataset names differ from the
native coir-eval task names.
"""

from typing import Optional


COIR_DATASET_ALIASES = {
    # MTEB-style / old names -> coir-eval task names
    "AppsRetrieval": "apps",
    "APPS": "apps",
    "apps": "apps",

    "SyntheticText2SQL": "synthetic-text2sql",
    "synthetictext2sql": "synthetic-text2sql",
    "synthetic-text2sql": "synthetic-text2sql",

    "CodeTransOceanDL": "codetrans-dl",
    "codetransdl": "codetrans-dl",
    "codetrans-dl": "codetrans-dl",

    "CodeTransOceanContest": "codetrans-contest",
    "codetranscontest": "codetrans-contest",
    "codetrans-contest": "codetrans-contest",

    "StackOverflowQA": "stackoverflow-qa",
    "stackoverflowqa": "stackoverflow-qa",
    "stackoverflow-qa": "stackoverflow-qa",

    "CodeFeedbackST": "codefeedback-st",
    "codefeedbackst": "codefeedback-st",
    "codefeedback-st": "codefeedback-st",

    "CodeFeedbackMT": "codefeedback-mt",
    "codefeedbackmt": "codefeedback-mt",
    "codefeedback-mt": "codefeedback-mt",
}


def canonicalize_coir_dataset_name(dataset: Optional[str]) -> str:
    if dataset is None:
        return ""

    raw = str(dataset)
    compact = raw.lower().replace("_", "").replace("-", "").replace(" ", "")

    # First try exact keys, then compact matching.
    if raw in COIR_DATASET_ALIASES:
        return COIR_DATASET_ALIASES[raw]

    for key, value in COIR_DATASET_ALIASES.items():
        key_compact = key.lower().replace("_", "").replace("-", "").replace(" ", "")
        if key_compact == compact:
            return value

    return raw
