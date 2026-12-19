"""
Paper-style ablation tables from code_only_baseline_significance.py output:
one table per dataset, rows = retrieval variants, columns = retriever x metric,
cells = score + significance stars vs. code_only (paired t-test,
Bonferroni-corrected per retriever).

Usage:
    PYTHONPATH=. python analysis/make_ablation_table.py \
        --csv analysis/significance/ablation_vs_code_only/retrieval_significance.csv \
        --out analysis/significance/ablation_vs_code_only/ablation_table.md
"""

import argparse
import os

import pandas as pd

RETRIEVERS = [("e5-base", "e5-base"), ("bge-m3", "bge-m3"), ("jina-code-0.5b", "jina-code-0.5b"),
              ("sfr-code-400m", "sfr-code-400m"), ("coderankembed", "CodeRank"), ("bm25", "BM25")]
METRICS = [("ndcg_cut_10", "NDCG@10"), ("recall_100", "R@100"), ("recall_1000", "R@1000")]

FIELD_NAMES = {
    "what_it_does": "What it does",
    "input_output": "Input/Output",
    "query_variants": "Query variants",
    "tags": "Keywords/Tags",
    "database_elements": "Database elements",
    "operation_tags": "Operation tags",
}
FIELDS = {
    "apps": ["what_it_does", "input_output", "query_variants", "tags"],
    "synthetic-text2sql": ["what_it_does", "query_variants", "database_elements", "operation_tags"],
}
DATASET_NAMES = {"apps": "APPS", "synthetic-text2sql": "Synthetic-Text2SQL"}


def row_order(dataset: str):
    rows = [
        ("Full metadata", None),
        ("metadata_only", "Metadata"),
        ("metadata_only_with_tags", "Metadata + Tags"),
        ("metadata_plus_code", "Metadata + Code"),
        ("metadata_plus_code_with_tags", "Metadata + Tags + Code"),
        ("rrf_metadata_code", "RRF (Code, Metadata)"),
        ("rrf_metadata_tags_code", "RRF (Code, Metadata + Tags)"),
        ("Single field", None),
    ]
    rows += [(f"field_{f}_only", FIELD_NAMES[f]) for f in FIELDS[dataset]]
    rows += [("Single field + code", None)]
    rows += [(f"field_{f}_plus_code", f"{FIELD_NAMES[f]} + Code") for f in FIELDS[dataset]]
    return rows


def cell(r) -> str:
    stars = r["stars"] if isinstance(r["stars"], str) else ""
    text = f"{r['method_mean']:.4f}{stars.replace('*', chr(92) + '*')}"  # escape for markdown
    if stars and r["delta"] > 0:
        return f"**{text}**"
    if stars and r["delta"] < 0:
        return f"{text}▼"
    return text


def build(df: pd.DataFrame) -> str:
    out = [
        "# Retrieval ablation vs. code-only\n",
        "Paired t-test of each variant against code-only retrieval with the same retriever, "
        "Bonferroni-corrected per (dataset, retriever) over all variants x metrics. "
        "\\* p<.05, \\*\\* p<.01, \\*\\*\\* p<.001; **bold** = significantly better than code-only, "
        "▼ = significantly worse, no star = no significant difference. "
        "⏳ = run not available.\n",
    ]
    for dataset in ["apps", "synthetic-text2sql"]:
        sub = df[df.dataset == dataset]
        if sub.empty:
            continue
        n = int(sub.n_paired_queries.iloc[0])
        out.append(f"## {DATASET_NAMES[dataset]} (N = {n:,} queries)\n")
        header = "| Representation | " + " | ".join(f"{rn} {mn}" for _, rn in RETRIEVERS for _, mn in METRICS) + " |"
        out.append(header)
        out.append("|---|" + "---:|" * (len(RETRIEVERS) * len(METRICS)))

        base_cells = []
        for rk, _ in RETRIEVERS:
            for mk, _ in METRICS:
                b = sub[(sub.setting == rk) & (sub.metric == mk)]
                base_cells.append(f"{b.baseline_mean.iloc[0]:.4f}" if len(b) else "⏳")
        out.append("| *Code only (baseline)* | " + " | ".join(base_cells) + " |")

        ncols = len(RETRIEVERS) * len(METRICS)
        for key, label in row_order(dataset):
            if label is None:
                out.append(f"| ***{key}*** |" + " |" * ncols)
                continue
            cells = []
            for rk, _ in RETRIEVERS:
                for mk, _ in METRICS:
                    r = sub[(sub.setting == rk) & (sub.metric == mk) & (sub.method == key)]
                    cells.append(cell(r.iloc[0]) if len(r) else "⏳")
            out.append(f"| {label} | " + " | ".join(cells) + " |")
        out.append("")
    return "\n".join(out)


def build_delta(df: pd.DataFrame) -> str:
    """One narrow markdown table per dataset x metric; cells = score+stars (delta vs. code-only)."""
    out = [
        "# Retrieval ablation vs. code-only (with deltas)\n",
        "Cells: score + stars (delta vs. code-only). \\* p<.05, \\*\\* p<.01, \\*\\*\\* p<.001 "
        "(paired t-test, Bonferroni-corrected per retriever); no star = not significant; "
        "a starred negative delta = significantly worse. ... = run not available.\n",
    ]
    for dataset in ["apps", "synthetic-text2sql"]:
        for mk, mn in METRICS:
            sub = df[(df.dataset == dataset) & (df.metric == mk)]
            if sub.empty:
                continue
            out.append(f"### {DATASET_NAMES[dataset]} - {mn}\n")
            out.append("| Representation | " + " | ".join(rn for _, rn in RETRIEVERS) + " |")
            out.append("|---|" + "---:|" * len(RETRIEVERS))
            base = []
            for rk, _ in RETRIEVERS:
                b = sub[sub.setting == rk]
                base.append(f"{b.baseline_mean.iloc[0]:.4f}" if len(b) else "...")
            out.append("| Code only (baseline) | " + " | ".join(base) + " |")
            for key, label in row_order(dataset):
                if label is None:
                    out.append(f"| **{key}** |" + " |" * len(RETRIEVERS))
                    continue
                cells = []
                for rk, _ in RETRIEVERS:
                    r = sub[(sub.setting == rk) & (sub.method == key)]
                    if not len(r):
                        cells.append("...")
                        continue
                    r = r.iloc[0]
                    stars = r["stars"] if isinstance(r["stars"], str) else ""
                    cells.append(f"{r['method_mean']:.4f}{stars.replace('*', chr(92) + '*')} ({r['delta']:+.4f})")
                out.append(f"| {label} | " + " | ".join(cells) + " |")
            out.append("")
    return "\n".join(out)


def build_text(df: pd.DataFrame) -> str:
    """Fixed-width version (one table per dataset x metric) for terminals / logs."""
    out = [
        "Stars: * p<.05  ** p<.01  *** p<.001  (paired t-test vs code-only, Bonferroni-corrected)",
        "No star = not significant.   v = significantly WORSE than code-only.   ... = run not available",
        "",
    ]
    for dataset in ["apps", "synthetic-text2sql"]:
        for mk, mn in METRICS:
            sub = df[(df.dataset == dataset) & (df.metric == mk)]
            if sub.empty:
                continue
            out.append(f"{DATASET_NAMES[dataset]} - {mn}")
            out.append(f"{'Representation':26s}" + "".join(f"{rn:>15s}" for _, rn in RETRIEVERS))
            out.append("-" * (26 + 15 * len(RETRIEVERS)))
            base = []
            for rk, _ in RETRIEVERS:
                b = sub[sub.setting == rk]
                base.append(f"{b.baseline_mean.iloc[0]:>15.4f}" if len(b) else f"{'...':>15s}")
            out.append(f"{'Code only (baseline)':26s}" + "".join(base))
            for key, label in row_order(dataset):
                if label is None:
                    out.append(f"[{key}]")
                    continue
                cells = []
                for rk, _ in RETRIEVERS:
                    r = sub[(sub.setting == rk) & (sub.method == key)]
                    if not len(r):
                        cells.append(f"{'...':>13s}  ")
                        continue
                    r = r.iloc[0]
                    stars = r["stars"] if isinstance(r["stars"], str) else ""
                    mark = " v" if stars and r["delta"] < 0 else "  "
                    cells.append(f"{r['method_mean']:.4f}{stars}".rjust(13) + mark)
                out.append(f"  {label:24s}" + "".join(cells))
            out.append("")
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--csv", default="analysis/significance/ablation_vs_code_only/retrieval_significance.csv")
    parser.add_argument("--out", default="analysis/significance/ablation_vs_code_only/ablation_table.md")
    parser.add_argument("--text", action="store_true", help="also print the fixed-width text version")
    args = parser.parse_args()
    df = pd.read_csv(args.csv)
    md = build(df)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(md)
    with open(os.path.splitext(args.out)[0] + "_with_delta.md", "w", encoding="utf-8") as f:
        f.write(build_delta(df))
    text = build_text(df)
    with open(os.path.splitext(args.out)[0] + ".txt", "w", encoding="utf-8") as f:
        f.write(text)
    print(text if args.text else md)


if __name__ == "__main__":
    main()
