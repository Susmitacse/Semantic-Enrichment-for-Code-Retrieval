"""
Fig. 2: code-only vs. description-enhanced retrieval-reranking pipelines,
nDCG@10 per retriever, one figure per dataset.

Bars per retriever (all read from the run files):
    Code retrieval            first stage on Code
    Code reranking            Code first stage, reranker sees Code
    Code|Desc retrieval       first stage on Code|Desc
    Code|Desc|Tags reranking  Code|Desc first stage, reranker sees Code|Desc|Tags

Green = first-stage retrieval, violet = reranking; light = code pipeline,
dark = description-enhanced pipeline.

Usage (after scripts/run_retrieval.sh and scripts/run_reranking.sh):
    python -m analysis.plot_fig2_stage_bars
    -> analysis/figures/fig2_<dataset>_stage_bars.{pdf,png}
"""

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from analysis.paper_layout import DATASETS, RETRIEVERS, reranking_run, retrieval_run  # noqa: E402

BARS = [
    ("Code retrieval", "#9AD9C6"),             # light teal
    ("Code reranking", "#CAB2D6"),             # light purple
    ("Code|Desc retrieval", "#1B9E77"),        # dark teal
    ("Code|Desc|Tags reranking", "#6A3D9A"),   # dark purple
]


def ndcg10(path) -> float:
    """nDCG@10 in % from a *_metrics.json file (NaN if the run is missing)."""
    if path is None:
        return np.nan
    with open(path, encoding="utf-8") as f:
        return 100 * json.load(f)["NDCG"]["NDCG@10"]


def values(dataset: str, retriever: str):
    return [
        ndcg10(retrieval_run(dataset, retriever, "code_only", kind="metrics")),
        ndcg10(reranking_run(dataset, retriever, "code", "code_only", kind="metrics")),
        ndcg10(retrieval_run(dataset, retriever, "metadata_plus_code", kind="metrics")),
        ndcg10(reranking_run(dataset, retriever, "metadata_code", "code_metadata_tags", kind="metrics")),
    ]


def plot(dataset: str, out_path: str) -> None:
    labels = [label for _, label in RETRIEVERS]
    data = np.array([values(dataset, r) for r, _ in RETRIEVERS])  # retrievers x bars
    x = np.arange(len(labels)) * 0.84
    width = 0.15
    offsets = np.array([-1.5, -0.5, 0.5, 1.5]) * width  # bars in a group touch

    fig, ax = plt.subplots(figsize=(6.0, 4.0), layout="constrained")  # 3:2, two-up in LNCS
    for k, ((name, colour), offset) in enumerate(zip(BARS, offsets)):
        bars = ax.bar(x + offset, np.nan_to_num(data[:, k]), width, label=name, color=colour)
        for bar, val in zip(bars, data[:, k]):
            cx = bar.get_x() + bar.get_width() / 2
            text = "n/a" if np.isnan(val) else f"{val:.1f}"
            ax.text(cx, (0 if np.isnan(val) else val) + 1.0, text, ha="center", va="bottom",
                    rotation=90, fontsize=10)

    ax.set_ylabel("nDCG@10", fontsize=15)
    ax.set_xticks(x)
    ax.set_xticklabels([lab.replace("CodeRankEmbed", "CodeRank\nEmbed") for lab in labels], fontsize=12)
    ax.tick_params(axis="y", labelsize=12)
    ax.set_ylim(0, 100)
    half_group = abs(offsets[0]) + width / 2
    ax.set_xlim(x[0] - half_group - 0.03, x[-1] + half_group + 0.03)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside upper center", ncol=2, frameon=False,
               fontsize=11, columnspacing=1.2, handlelength=1.4, labelspacing=0.3)
    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.45)
    ax.set_axisbelow(True)
    fig.savefig(out_path + ".pdf")
    fig.savefig(out_path + ".png", dpi=200)
    plt.close(fig)

    print(f"\n{dataset} (nDCG@10, %)")
    print("  " + " | ".join(f"{name:>24}" for name, _ in BARS))
    for (_, label), row in zip(RETRIEVERS, data):
        print(f"  {label:<13}" + " | ".join(f"{v:>24.2f}" for v in row))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out_dir", default="analysis/figures")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    for dataset in DATASETS:
        plot(dataset, os.path.join(args.out_dir, f"fig2_{dataset}_stage_bars"))
    print(f"[save] {args.out_dir}/fig2_*")


if __name__ == "__main__":
    main()
