#!/usr/bin/env python3
"""
Run any pipeline stage from a YAML config file instead of remembering CLI flags.

Usage:
    python scripts/run_experiment.py --config configs/retrieval_apps_e5base.yaml
    python scripts/run_experiment.py --config configs/reranking_apps_e5base.yaml --dry_run

A config file is just the stage's CLI flags spelled out as YAML key: value
pairs, plus one required "stage" key. See configs/*.yaml for one example per
stage (metadata_generation, doc2query_generation, hyde_generation, retrieval,
reranking). List-valued keys (e.g. "representation", "mode") become
space-separated CLI args; boolean keys become a bare flag when true (e.g.
"force_regenerate: true" -> --force_regenerate) and are omitted when false.

This does not duplicate any argument-parsing logic -- it just translates the
config into the exact same command line documented in each script under
scripts/, then runs it. --dry_run prints the command without running it, to
check a config is doing what you expect before spending real API calls.
"""

import argparse
import subprocess
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]

STAGE_ENTRY_POINTS = {
    "metadata_generation": "generate_metadata.py",
    "doc2query_generation": "generate_doc2query.py",
    "hyde_generation": "generate_hyde.py",
    "retrieval": "retrieve.py",
    "reranking": "rerank.py",
}


def build_command(config: dict) -> list:
    stage = config.get("stage")
    if stage not in STAGE_ENTRY_POINTS:
        raise ValueError(
            f"Unknown or missing 'stage': {stage!r}. "
            f"Must be one of: {', '.join(STAGE_ENTRY_POINTS)}"
        )

    entry_point = STAGE_ENTRY_POINTS[stage]
    cmd = [sys.executable, str(REPO_ROOT / entry_point)]

    for key, value in config.items():
        if key == "stage":
            continue

        flag = f"--{key}"

        if isinstance(value, bool):
            if value:
                cmd.append(flag)
            continue

        if isinstance(value, list):
            cmd.append(flag)
            cmd.extend(str(v) for v in value)
            continue

        cmd.extend([flag, str(value)])

    return cmd


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a pipeline stage (generation/retrieval/reranking) from a YAML config file."
    )
    parser.add_argument("--config", required=True, help="Path to a YAML config file. See configs/.")
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Print the command that would run, without actually running it.",
    )
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    cmd = build_command(config)
    print("[run_experiment] config:", args.config, flush=True)
    print("[run_experiment] command:", " ".join(cmd), flush=True)

    if args.dry_run:
        print("[run_experiment] --dry_run set, not running.", flush=True)
        return

    subprocess.run(cmd, cwd=REPO_ROOT, check=True)


if __name__ == "__main__":
    main()
