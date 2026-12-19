"""
Batch significance testing over the pre-existing (pre-this-session) retrieval
results in retrieval_results/<dataset>/<retriever_folder>/.

For each (dataset, retriever_folder) group that has a code_only ranked_results
file, runs the same paired-t-test + Bonferroni methodology as
analysis/significance_testing.py: baseline=code_only, compared against every
other mode found in that same folder (same retriever mechanism, same
embedding model), on ndcg_cut_10 and ndcg_cut_1.

No retrieval is rerun -- this only recomputes per-query scores from the
already-saved *_ranked_results.json files.
"""

import csv
import os
import re
from typing import Dict, List, Tuple

from analysis.significance_testing import run_family

RESULTS_ROOT = "retrieval_results"
OUTPUT_DIR = "analysis/significance/old_runs"

# Directory name -> COIR dataset key (only needed when they differ).
DATASET_KEY_OVERRIDES = {}


def discover_groups(root: str) -> List[Tuple[str, str, str]]:
    """Returns list of (dataset, retriever_folder, folder_path)."""
    groups = []
    for dataset in sorted(os.listdir(root)):
        dataset_dir = os.path.join(root, dataset)
        if not os.path.isdir(dataset_dir) or dataset.startswith("."):
            continue
        for retriever_folder in sorted(os.listdir(dataset_dir)):
            folder_path = os.path.join(dataset_dir, retriever_folder)
            if not os.path.isdir(folder_path) or retriever_folder.startswith("."):
                continue
            groups.append((dataset, retriever_folder, folder_path))
    return groups


def longest_common_suffix(strings: List[str]) -> str:
    if not strings:
        return ""
    shortest = min(strings, key=len)
    suffix = ""
    for i in range(1, len(shortest) + 1):
        candidate = shortest[-i:]
        if all(s.endswith(candidate) for s in strings):
            suffix = candidate
        else:
            break
    return suffix


def parse_modes_in_folder(folder_path: str, dataset: str) -> Dict[str, str]:
    """Returns {mode_name: full_ranked_results_path} for one folder."""
    files = [
        f for f in os.listdir(folder_path)
        if f.endswith("_ranked_results.json") and f.startswith(dataset + "_")
    ]
    if not files:
        return {}

    stripped = [f[len(dataset) + 1: -len("_ranked_results.json")] for f in files]
    model_suffix = longest_common_suffix(stripped)
    # model_suffix should look like "_intfloat__e5-base-v2"; trim to the
    # leading underscore boundary so we don't eat into a mode name.
    if "__" not in model_suffix:
        # Not a reliable shared-model suffix; bail out rather than guess wrong.
        return {}

    modes: Dict[str, str] = {}
    for f, s in zip(files, stripped):
        if not s.endswith(model_suffix):
            continue
        mode = s[: -len(model_suffix)]
        mode = mode.rstrip("_")
        if mode:
            modes[mode] = os.path.join(folder_path, f)

    return modes


def main() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    groups = discover_groups(RESULTS_ROOT)

    all_rows = []
    skipped = []

    for dataset, retriever_folder, folder_path in groups:
        dataset_key = DATASET_KEY_OVERRIDES.get(dataset, dataset)
        modes = parse_modes_in_folder(folder_path, dataset)

        if "code_only" in modes:
            baseline_mode = "code_only"
        elif "rrf_metadata" in modes and "rrf_metadata_tags" in modes:
            # Pure metadata<>code fusion retrievers have no code_only mode --
            # use the no-tags fusion as the natural baseline instead, same
            # choice made for the new rrf_metadata_code vs rrf_doc2query_code
            # comparisons this session.
            baseline_mode = "rrf_metadata"
        else:
            skipped.append((dataset, retriever_folder, f"no usable baseline; modes found: {list(modes.keys())}"))
            continue

        comparisons = [
            {"label": mode, "path": path}
            for mode, path in modes.items()
            if mode != baseline_mode
        ]

        if not comparisons:
            skipped.append((dataset, retriever_folder, f"only {baseline_mode} present, nothing to compare"))
            continue

        family_name = f"{dataset}_{retriever_folder}"
        print(f"\n=== {family_name} ===")
        print(f"baseline={baseline_mode}, comparisons={[c['label'] for c in comparisons]}")

        try:
            rows = run_family(
                dataset=dataset_key,
                family_name=family_name,
                baseline={"label": baseline_mode, "path": modes[baseline_mode]},
                comparisons=comparisons,
                metrics=["ndcg_cut_10", "ndcg_cut_1"],
            )
        except Exception as e:
            print(f"FAILED: {repr(e)}")
            skipped.append((dataset, retriever_folder, repr(e)))
            continue

        for row in rows:
            flag = "*" if row["significant_at_0.05"] else " "
            print(
                f"{flag} {row['comparison']:30s} {row['metric']:14s} "
                f"delta={row['delta']:+.4f} t={row['t_stat']:+.3f} "
                f"p_raw={row['p_value_raw']:.5f} p_bonf={row['p_value_bonferroni']:.5f}"
            )

        out_path = os.path.join(OUTPUT_DIR, f"{family_name}_significance.csv")
        fieldnames = [
            "family", "dataset", "baseline", "comparison", "metric",
            "n_paired_queries", "baseline_mean", "comparison_mean", "delta",
            "t_stat", "p_value_raw", "n_comparisons_in_family",
            "p_value_bonferroni", "significant_at_0.05",
        ]
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow(row)

        all_rows.extend(rows)

    combined_path = os.path.join(OUTPUT_DIR, "_all_old_runs_significance.csv")
    fieldnames = [
        "family", "dataset", "baseline", "comparison", "metric",
        "n_paired_queries", "baseline_mean", "comparison_mean", "delta",
        "t_stat", "p_value_raw", "n_comparisons_in_family",
        "p_value_bonferroni", "significant_at_0.05",
    ]
    with open(combined_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in all_rows:
            writer.writerow(row)

    print(f"\n\n[save] combined CSV: {combined_path}")
    print(f"[save] {len(all_rows)} total comparison rows across {len(groups) - len(skipped)} groups")

    if skipped:
        print(f"\n[skipped {len(skipped)} groups]")
        for dataset, retriever_folder, reason in skipped:
            print(f"  {dataset}/{retriever_folder}: {reason}")


if __name__ == "__main__":
    main()
