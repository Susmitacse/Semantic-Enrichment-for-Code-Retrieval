"""
Figures for the retrieval ablation vs. code-only (reads the CSV written by
analysis/code_only_baseline_significance.py):

  1. heatmap_<metric>.{png,pdf}: one panel per dataset; rows = representations,
     columns = retrievers; cell colour = delta vs. code-only where the paired
     t-test is significant (blue = better, red = worse), neutral gray = no
     significant difference. Cells are annotated with delta + stars; the best
     representation per retriever is outlined.
  2. main_methods_<metric>.{png,pdf}: dot plot of Code only / Metadata /
     Metadata + Code / RRF per retriever, one panel per dataset.

Usage:
    PYTHONPATH=. python analysis/plot_retrieval_ablation.py
    -> analysis/figures/retrieval_ablation/
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from analysis.make_ablation_table import DATASET_NAMES, RETRIEVERS, row_order  # noqa: E402

METRIC_NAMES = {"ndcg_cut_10": "NDCG@10", "recall_100": "Recall@100"}

# Palette (reference instance of the dataviz skill): text tokens, surface,
# blue <-> red diverging pair with a neutral gray midpoint, categorical slots 1-3.
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
SURFACE = "#fcfcfb"
NEUTRAL = "#f0efec"
GRID = "#e4e3df"
DIVERGING = LinearSegmentedColormap.from_list(
    "red_gray_blue",
    ["#8f1f1e", "#e34948", "#f4b9b5", NEUTRAL, "#b7d3f6", "#2a78d6", "#104281"],
)
CATEGORICAL = {"Metadata + Code": "#2a78d6", "RRF (Code, Metadata)": "#eb6834", "Metadata": "#1baf7a"}
CODE_ONLY_COLOR = "#8a8984"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "text.color": TEXT_PRIMARY,
    "axes.labelcolor": TEXT_SECONDARY,
    "xtick.color": TEXT_SECONDARY,
    "ytick.color": TEXT_PRIMARY,
    "axes.edgecolor": GRID,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
})


def short_stars(stars) -> str:
    return stars if isinstance(stars, str) else ""


def heatmap_panel(ax, df: pd.DataFrame, dataset: str, metric: str, norm) -> None:
    sub = df[(df.dataset == dataset) & (df.metric == metric)]
    ret_keys = [rk for rk, _ in RETRIEVERS]
    # layout rows: ("group", name) header rows, ("code", ...) baseline row, ("method", key, label)
    layout = [("method", "code_only", "Code only (baseline)")]
    for key, label in row_order(dataset):
        if label is not None:
            layout.append(("method", key, label))

    best = {}
    for rk in ret_keys:
        s = sub[sub.setting == rk]
        if len(s):
            cand = [(s.baseline_mean.iloc[0], "code_only")] + list(zip(s.method_mean, s.method))
            best[rk] = max(cand)[1]

    for i, (kind, key, label) in enumerate(layout):
        if kind == "group":
            ax.text(-0.02, i + 0.62, key, transform=ax.get_yaxis_transform(), ha="right", va="center",
                    fontsize=8.5, fontweight="bold", color=TEXT_SECONDARY)
            ax.axhline(i + 0.98, xmin=0, xmax=1, color=GRID, linewidth=0.8)
            continue
        for j, rk in enumerate(ret_keys):
            s = sub[sub.setting == rk]
            if key == "code_only":
                if not len(s):
                    continue
                color, line1, line2, tcol = "white", f"{s.baseline_mean.iloc[0]:.3f}", "baseline", TEXT_PRIMARY
                edge = GRID
            else:
                r = s[s.method == key]
                if not len(r):
                    ax.add_patch(Rectangle((j + 0.03, i + 0.05), 0.94, 0.9, facecolor="white", edgecolor=GRID))
                    ax.text(j + 0.5, i + 0.5, "n/a", ha="center", va="center", fontsize=8, color=TEXT_SECONDARY)
                    continue
                r = r.iloc[0]
                sig = bool(r["significant_at_0.05"])
                color = DIVERGING(norm(r["delta"])) if sig else NEUTRAL
                line1 = f"{r['method_mean']:.3f}"
                line2 = f"{r['delta']:+.3f}{short_stars(r['stars'])}" if sig else f"{r['delta']:+.3f} n.s."
                dark = sig and abs(norm(r["delta"]) - 0.5) > 0.3
                tcol = "white" if dark else TEXT_PRIMARY
                edge = "none"
            is_best = best.get(rk) == key
            ax.add_patch(Rectangle((j + 0.03, i + 0.05), 0.94, 0.9, facecolor=color,
                                   edgecolor=TEXT_PRIMARY if is_best else edge,
                                   linewidth=2.0 if is_best else 0.8))
            ax.text(j + 0.5, i + 0.36, line1, ha="center", va="center", fontsize=8.5,
                    fontweight="bold", color=tcol)
            ax.text(j + 0.5, i + 0.7, line2, ha="center", va="center", fontsize=7, color=tcol)

    ax.set_xlim(0, len(ret_keys))
    ax.set_ylim(len(layout), 0)
    ax.set_xticks(np.arange(len(ret_keys)) + 0.5)
    ax.set_xticklabels([rn for _, rn in RETRIEVERS], fontsize=9, fontweight="bold", color=TEXT_PRIMARY)
    ax.xaxis.tick_top()
    ax.set_xlabel("Retriever", fontsize=9, color=TEXT_SECONDARY, labelpad=6)
    ax.xaxis.set_label_position("top")
    ticks = [i + 0.5 for i, (kind, _, _) in enumerate(layout) if kind == "method"]
    labels = [lbl for kind, _, lbl in layout if kind == "method"]
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Representation (method)", fontsize=9, color=TEXT_SECONDARY, labelpad=8)
    ax.tick_params(length=0)
    for s_ in ax.spines.values():
        s_.set_visible(False)
    n = int(sub.n_paired_queries.iloc[0])
    ax.set_title(f"{DATASET_NAMES[dataset]}  (N = {n:,} queries)", fontsize=11, fontweight="bold",
                 pad=12, loc="left")


def plot_heatmap(df: pd.DataFrame, metric: str, out_dir: str) -> None:
    norm = TwoSlopeNorm(vmin=-0.3, vcenter=0.0, vmax=0.3)
    fig, axes = plt.subplots(1, 2, figsize=(15, 8.4), gridspec_kw={"wspace": 0.55})
    for ax, dataset in zip(axes, ["apps", "synthetic-text2sql"]):
        heatmap_panel(ax, df, dataset, metric, norm)

    cax = fig.add_axes([0.33, 0.085, 0.34, 0.016])
    sm = plt.cm.ScalarMappable(norm=norm, cmap=DIVERGING)
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal", extend="both")
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=8, length=0)
    cb.set_label(f"Δ {METRIC_NAMES[metric]} vs. code-only   (red = worse, blue = better; colour clipped at ±0.3)",
                 fontsize=8.5, color=TEXT_SECONDARY, labelpad=4)
    fig.text(0.5, 0.018,
             "Cell: score (bold) and Δ vs. code-only with significance (paired t-test, Bonferroni per retriever; "
             "* p<.05, ** p<.01, *** p<.001).  Gray / n.s. = no significant difference.  "
             "Black box = best method for that retriever.",
             fontsize=8, color=TEXT_SECONDARY, ha="center")
    fig.suptitle(f"Retrieval ablation — {METRIC_NAMES[metric]} for every retriever and method",
                 x=0.02, y=0.985, ha="left", fontsize=13, fontweight="bold")
    fig.subplots_adjust(left=0.14, right=0.985, top=0.86, bottom=0.15)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out_dir, f"heatmap_{metric}.{ext}"), dpi=200)
    plt.close(fig)


def plot_main_methods(df: pd.DataFrame, metric: str, out_dir: str) -> None:
    methods = [("metadata_only", "Metadata"), ("rrf_metadata_code", "RRF (Code, Metadata)"),
               ("metadata_plus_code", "Metadata + Code")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4), sharex=True, gridspec_kw={"wspace": 0.35})
    for ax, dataset in zip(axes, ["apps", "synthetic-text2sql"]):
        sub = df[(df.dataset == dataset) & (df.metric == metric)]
        for y, (rk, rn) in enumerate(RETRIEVERS):
            s = sub[sub.setting == rk]
            base = s.baseline_mean.iloc[0]
            vals = [s[s.method == m].method_mean.iloc[0] for m, _ in methods]
            lo, hi = min([base] + vals), max([base] + vals)
            ax.plot([lo, hi], [y, y], color=GRID, linewidth=2, zorder=1, solid_capstyle="round")
            ax.scatter([base], [y], s=46, facecolor=SURFACE, edgecolor=CODE_ONLY_COLOR, linewidth=1.6,
                       zorder=3, label="Code only" if y == 0 else None)
            for (m, lbl), v in zip(methods, vals):
                r = s[s.method == m].iloc[0]
                ax.scatter([v], [y], s=46, color=CATEGORICAL[lbl], edgecolor=SURFACE, linewidth=1.5,
                           zorder=4 if lbl == "Metadata + Code" else 3, label=lbl if y == 0 else None,
                           marker="o" if r["significant_at_0.05"] else "X")
            best = max(zip(vals, [lbl for _, lbl in methods]))
            ax.text(1.02, y, f"best: {best[1]}" if best[0] > base else "best: Code only",
                    transform=ax.get_yaxis_transform(), va="center", fontsize=7.5, color=TEXT_SECONDARY)
        ax.set_yticks(range(len(RETRIEVERS)))
        ax.set_yticklabels([rn for _, rn in RETRIEVERS])
        ax.set_ylim(len(RETRIEVERS) - 0.5, -0.5)
        ax.set_xlim(0, 1)
        ax.grid(axis="x", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        for s_ in ("top", "right", "left"):
            ax.spines[s_].set_visible(False)
        ax.set_xlabel(METRIC_NAMES[metric])
        ax.set_title(DATASET_NAMES[dataset], loc="left", fontsize=10, fontweight="bold")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 0.93))
    fig.suptitle(f"Which representation retrieves best? ({METRIC_NAMES[metric]})", x=0.02, ha="left",
                 fontsize=12, fontweight="bold")
    fig.text(0.02, 0.01, "Filled dot = significantly different from code-only; X = not significant "
             "(paired t-test, Bonferroni).", fontsize=7.5, color=TEXT_SECONDARY)
    fig.subplots_adjust(left=0.1, right=0.86, top=0.75, bottom=0.2)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out_dir, f"main_methods_{metric}.{ext}"), dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--csv", default="analysis/significance/ablation_vs_code_only/retrieval_significance.csv")
    parser.add_argument("--out_dir", default="analysis/figures/retrieval_ablation")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    df = pd.read_csv(args.csv)
    for metric in ["ndcg_cut_10", "recall_100"]:
        plot_heatmap(df, metric, args.out_dir)
        plot_main_methods(df, metric, args.out_dir)
    print(f"[save] {args.out_dir}")


if __name__ == "__main__":
    main()
