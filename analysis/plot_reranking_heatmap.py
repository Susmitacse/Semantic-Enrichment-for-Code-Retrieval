"""
Reranking heatmap, same design as analysis/plot_retrieval_ablation.py: one
panel per dataset; columns = first-stage retrievers, rows = reranking
pipelines (first-stage representation -> reranker input); cells = score and
delta vs. the all-code pipeline (code retrieval -> code-only reranking), with
colour only where the paired t-test is significant.

Reads the RERANK/ final rows of the CSV written by
    PYTHONPATH=. python analysis/code_only_baseline_significance.py \
        --datasets apps synthetic-text2sql --retrieval_methods none \
        --reranking_metrics ndcg_cut_3 ndcg_cut_10 \
        --output_dir analysis/significance/reranking_vs_code_only

Usage:
    PYTHONPATH=. python analysis/plot_reranking_heatmap.py
    -> analysis/figures/reranking/heatmap_rerank_<metric>.{png,pdf}
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle

from analysis.make_ablation_table import DATASET_NAMES
from analysis.plot_retrieval_ablation import (
    DIVERGING,
    GRID,
    NEUTRAL,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    short_stars,
)

RETRIEVERS = [("e5-base", "e5-base"), ("bge-m3", "bge-m3"), ("jina-code-0.5b", "jina-code-0.5b"), ("bm25", "BM25")]
METRIC_NAMES = {"ndcg_cut_3": "NDCG@3", "ndcg_cut_10": "NDCG@10"}

# (kind, csv method label or group name, display label)
LAYOUT = [
    ("method", "baseline", "Code → Code (baseline)"),
    ("method", "retr:metadata_code + rerank:code", "Metadata+Code → Code"),
    ("method", "retr:metadata_tags_code + rerank:code", "Metadata+Tags+Code → Code"),
    ("method", "retr:metadata_code + rerank:code_metadata", "Metadata+Code → Code+Metadata"),
    ("method", "retr:metadata_code + rerank:code_metadata_tags", "Metadata+Code → Code+Metadata+Tags"),
]


def panel(ax, df: pd.DataFrame, dataset: str, metric: str, norm) -> None:
    sub = df[(df.dataset == dataset) & (df.metric == metric)]
    setting = {rk: f"RERANK final / {rk}" for rk, _ in RETRIEVERS}

    best = {}
    for rk, _ in RETRIEVERS:
        s = sub[sub.setting == setting[rk]]
        if len(s):
            best[rk] = max([(s.baseline_mean.iloc[0], "baseline")] + list(zip(s.method_mean, s.method)))[1]

    for i, (kind, key, label) in enumerate(LAYOUT):
        if kind == "group":
            ax.text(-0.02, i + 0.62, key, transform=ax.get_yaxis_transform(), ha="right", va="center",
                    fontsize=8.5, fontweight="bold", color=TEXT_SECONDARY)
            ax.axhline(i + 0.98, color=GRID, linewidth=0.8)
            continue
        for j, (rk, _) in enumerate(RETRIEVERS):
            s = sub[sub.setting == setting[rk]]
            if not len(s):
                continue
            if key == "baseline":
                color, line1, line2, tcol, edge = "white", f"{s.baseline_mean.iloc[0]:.3f}", "baseline", TEXT_PRIMARY, GRID
            else:
                r = s[s.method == key]
                if not len(r):
                    continue
                r = r.iloc[0]
                sig = bool(r["significant_at_0.05"])
                color = DIVERGING(norm(r["delta"])) if sig else NEUTRAL
                line1 = f"{r['method_mean']:.3f}"
                line2 = f"{r['delta']:+.3f}{short_stars(r['stars'])}" if sig else f"{r['delta']:+.3f} n.s."
                tcol = "white" if sig and abs(norm(r["delta"]) - 0.5) > 0.3 else TEXT_PRIMARY
                edge = "none"
            is_best = best.get(rk) == key
            ax.add_patch(Rectangle((j + 0.03, i + 0.05), 0.94, 0.9, facecolor=color,
                                   edgecolor=TEXT_PRIMARY if is_best else edge, linewidth=2.0 if is_best else 0.8))
            ax.text(j + 0.5, i + 0.36, line1, ha="center", va="center", fontsize=8.5, fontweight="bold", color=tcol)
            ax.text(j + 0.5, i + 0.7, line2, ha="center", va="center", fontsize=7, color=tcol)

    ax.set_xlim(0, len(RETRIEVERS))
    ax.set_ylim(len(LAYOUT), 0)
    ax.set_xticks(np.arange(len(RETRIEVERS)) + 0.5)
    ax.set_xticklabels([rn for _, rn in RETRIEVERS], fontsize=9, fontweight="bold", color=TEXT_PRIMARY)
    ax.xaxis.tick_top()
    ax.set_xlabel("First-stage retriever", fontsize=9, color=TEXT_SECONDARY, labelpad=6)
    ax.xaxis.set_label_position("top")
    ax.set_yticks([i + 0.5 for i, (k, _, _) in enumerate(LAYOUT) if k == "method"])
    ax.set_yticklabels([lbl for k, _, lbl in LAYOUT if k == "method"], fontsize=8.5)
    ax.set_ylabel("Pipeline: first-stage representation → reranker input", fontsize=9, color=TEXT_SECONDARY, labelpad=8)
    ax.tick_params(length=0)
    for s_ in ax.spines.values():
        s_.set_visible(False)
    n = int(sub.n_paired_queries.iloc[0])
    ax.set_title(f"{DATASET_NAMES[dataset]}  (N = {n:,} queries)", fontsize=11, fontweight="bold", pad=12, loc="left")


def plot(df: pd.DataFrame, metric: str, out_dir: str) -> None:
    norm = TwoSlopeNorm(vmin=-0.3, vcenter=0.0, vmax=0.3)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.4), gridspec_kw={"wspace": 0.75})
    for ax, dataset in zip(axes, ["apps", "synthetic-text2sql"]):
        panel(ax, df, dataset, metric, norm)
    cax = fig.add_axes([0.33, 0.17, 0.34, 0.022])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=DIVERGING), cax=cax, orientation="horizontal", extend="both")
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=8, length=0)
    cb.set_label(f"Δ {METRIC_NAMES[metric]} vs. Code → Code   (red = worse, blue = better; colour clipped at ±0.3)",
                 fontsize=8.5, color=TEXT_SECONDARY, labelpad=4)
    fig.text(0.5, 0.02,
             "Cell: score (bold) and Δ vs. the code-only pipeline with significance (paired t-test, Bonferroni per "
             "retriever; * p<.05, ** p<.01, *** p<.001).\nGray / n.s. = no significant difference.  "
             "Black box = best pipeline for that retriever.  Reranker: Qwen2.5-Coder-7B pointwise, top-100.",
             fontsize=8, color=TEXT_SECONDARY, ha="center")
    fig.suptitle(f"Reranking — {METRIC_NAMES[metric]} for every retriever and pipeline",
                 x=0.02, y=0.985, ha="left", fontsize=13, fontweight="bold")
    fig.subplots_adjust(left=0.19, right=0.985, top=0.8, bottom=0.32)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out_dir, f"heatmap_rerank_{metric}.{ext}"), dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--csv", default="analysis/significance/reranking_vs_code_only/reranking_significance.csv")
    parser.add_argument("--out_dir", default="analysis/figures/reranking")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    df = pd.read_csv(args.csv)
    df = df[df.setting.str.startswith("RERANK final")]
    for metric in METRIC_NAMES:
        plot(df, metric, args.out_dir)
    print(f"[save] {args.out_dir}")


if __name__ == "__main__":
    main()
