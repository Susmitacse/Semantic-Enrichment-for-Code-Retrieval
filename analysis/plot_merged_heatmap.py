"""
One merged retrieval heatmap per metric, drawn at LNCS \\textwidth: APPS and
Synthetic-Text2SQL side by side, sharing the 6 retriever rows, so a single
figure replaces the separate per-dataset heatmaps. Columns use the short labels
of plot_compact_heatmaps.py (define them in the caption).

Colour = score scaled within each retriever and dataset (viridis, yellow =
best; a row whose scores span less than MIN_RANGE is not stretched to the full
colormap, so tiny differences stay visually tiny); bold = best per retriever and dataset; * = significantly different from
code-only (paired t-test, Bonferroni per retriever, p < .05).

With --dataset, the panels are instead that dataset's metrics side by side
(e.g. APPS NDCG@10 | APPS Recall@100).

Usage:
    PYTHONPATH=. python analysis/plot_merged_heatmap.py [--metrics ndcg_cut_10 recall_100]
    -> analysis/figures/merged_heatmap/retrieval_merged_<metric>.{pdf,png}
    PYTHONPATH=. python analysis/plot_merged_heatmap.py --dataset apps synthetic-text2sql \
        --metrics ndcg_cut_10 recall_100 --colorbar
    -> analysis/figures/merged_heatmap/retrieval_<dataset>_<metric>_<metric>.{pdf,png}
       (same page size, cropped to content, each with the colour bar)
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from matplotlib.transforms import Bbox  # noqa: E402

from analysis.plot_compact_heatmaps import SHORT  # noqa: E402
from analysis.plot_paper_heatmaps import HEATMAP_COLUMNS, matrix  # noqa: E402

DATASETS = [("apps", "APPS"), ("synthetic-text2sql", "Synthetic-Text2SQL")]
RETRIEVERS = [("e5-base", "E5-Base"), ("bge-m3", "BGE-M3"), ("jina-code-0.5b", "Jina-Code"),
              ("coderankembed", "CodeRank"), ("bm25", "BM25")]
METRICS = {"ndcg_cut_10": "nDCG@10", "recall_100": "Recall@100", "recall_1000": "Recall@1000"}
TEXT_WIDTH_IN = 12.2 / 2.54  # LNCS \textwidth
LEFT_IN, TOP_IN, BOTTOM_IN, RIGHT_IN = 0.50, 0.34, 0.16, 0.40
GAP_CELLS = 1  # space between neighbouring heatmaps, in cell widths
CBAR_X_IN, CBAR_W_IN = 0.10, 0.07  # colour bar offset into / width within the right margin
# panel height and gaps are laid out for the widest column set, so all figures share one page size
MAX_COLS = max(len(c) for c in HEATMAP_COLUMNS.values())
FONT = 4.9
MIN_RANGE = 0.05  # smallest score range stretched over the full colormap
TEXT = "#0b0b0b"

plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix"})


def fmt(v: float) -> str:
    s = f"{v:.3f}"
    return "1.00" if s.startswith("1") else s.lstrip("0")


def draw(df: pd.DataFrame, panels, titles, colorbar: bool = False):
    """panels: [(dataset, metric)] drawn left to right, sharing the retriever rows."""
    n_cols = [len(HEATMAP_COLUMNS[ds]) for ds, _ in panels]
    cell = (TEXT_WIDTH_IN - LEFT_IN - RIGHT_IN) / (len(panels) * MAX_COLS + (len(panels) - 1) * GAP_CELLS)
    slot, gap = MAX_COLS * cell, GAP_CELLS * cell
    grid_h = len(RETRIEVERS) * cell * 0.62
    fig_h = BOTTOM_IN + grid_h + TOP_IN
    fig = plt.figure(figsize=(TEXT_WIDTH_IN, fig_h))
    for k, ((ds, metric), title, nc) in enumerate(zip(panels, titles, n_cols)):
        # every panel gets the same slot (position and width) whatever its column count, so figures
        # of different datasets have identical layouts; panels with fewer columns get wider cells
        x0 = LEFT_IN + k * (slot + gap)
        ax = fig.add_axes([x0 / TEXT_WIDTH_IN, BOTTOM_IN / fig_h, slot / TEXT_WIDTH_IN, grid_h / fig_h])
        rows = HEATMAP_COLUMNS[ds]
        sub = df[(df.dataset == ds) & (df.metric == metric)]
        score, _, stars = matrix(sub, rows, RETRIEVERS)
        score, stars = score.T, [list(r) for r in zip(*stars)]  # rows = retrievers
        lo = np.nanmin(score, axis=1, keepdims=True)
        hi = np.nanmax(score, axis=1, keepdims=True)
        # scale within the row, but never over less than MIN_RANGE: rows whose scores barely
        # differ (e.g. recall ~.999-1.0) stay near one colour instead of spanning the colormap
        shade = 1 - (hi - score) / np.maximum(hi - lo, MIN_RANGE)
        ax.imshow(shade, cmap="viridis", vmin=0, vmax=1, aspect="auto")
        best = np.nanargmax(score, axis=1)
        # bold only when the best score is unique at the printed precision
        unique_best = [sum(fmt(v) == fmt(row[b]) for v in row if not np.isnan(v)) == 1
                       for row, b in zip(score, best)]
        for i in range(score.shape[0]):
            for j in range(score.shape[1]):
                if np.isnan(score[i, j]):
                    ax.text(j, i, "–", ha="center", va="center", fontsize=FONT, color=TEXT)
                    continue
                ax.text(j, i, fmt(score[i, j]) + stars[i][j], ha="center", va="center", fontsize=FONT,
                        color="white" if shade[i, j] < 0.55 else TEXT,
                        fontweight="bold" if best[i] == j and unique_best[i] else "normal")
        ax.set_xticks(range(nc))
        ax.set_xticklabels([SHORT[key] for key, _ in rows], fontsize=FONT + 0.4, rotation=40, ha="left",
                           rotation_mode="anchor")
        ax.xaxis.tick_top()
        ax.set_yticks(range(len(RETRIEVERS)))
        ax.set_yticklabels([rn for _, rn in RETRIEVERS] if k == 0 else [], fontsize=FONT + 0.8)
        ax.set_xticks(np.arange(-0.5, nc, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(RETRIEVERS), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=0.8)
        ax.tick_params(which="both", length=0, pad=1.5)
        for s in ax.spines.values():
            s.set_visible(False)
        # panel title (metric) below the heatmap; the column labels stay on top
        ax.xaxis.set_label_position("bottom")
        ax.set_xlabel(title, fontsize=FONT + 1.4, labelpad=2)
    if colorbar:  # drawn in the reserved right margin, so figures with and without it stay the same size
        cax = fig.add_axes([(TEXT_WIDTH_IN - RIGHT_IN + CBAR_X_IN) / TEXT_WIDTH_IN, BOTTOM_IN / fig_h,
                            CBAR_W_IN / TEXT_WIDTH_IN, grid_h / fig_h])
        cb = fig.colorbar(plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(0, 1)), cax=cax, ticks=[0, 1])
        labels = cb.ax.set_yticklabels(["worst", "best"], fontsize=FONT + 0.4)
        labels[0].set_va("bottom")  # keep both labels within the bar's height (not clipped by the page)
        labels[1].set_va("top")
        cb.ax.tick_params(length=0, pad=1.5)
        cb.outline.set_visible(False)
    return fig


def save_cropped(figs_paths) -> None:
    """Crop every figure to one shared box: the union of their content boxes, so there is no
    empty margin and figures meant to be stacked (same layout) keep exactly the same page size."""
    boxes = [fig.get_tightbbox(fig.canvas.get_renderer()) for fig, _ in figs_paths]
    box = Bbox.union(boxes).padded(0.01)
    for fig, path in figs_paths:
        for ext in ("pdf", "png"):
            fig.savefig(f"{path}.{ext}", dpi=400, bbox_inches=box)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--csv", default="analysis/significance/ablation_heatmap/retrieval_significance.csv")
    parser.add_argument("--out_dir", default="analysis/figures/merged_heatmap")
    parser.add_argument("--metrics", nargs="+", default=list(METRICS))
    parser.add_argument("--dataset", choices=[d for d, _ in DATASETS], nargs="+", default=None,
                        help="one figure per dataset with --metrics side by side; several datasets are "
                             "cropped to the same page size so they can be stacked")
    parser.add_argument("--no_colorbar", dest="colorbar", action="store_false",
                        help="omit the worst-best colour bar (drawn by default)")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    df = pd.read_csv(args.csv)
    if args.dataset:
        figs = []
        for ds in args.dataset:
            fig = draw(df, [(ds, m) for m in args.metrics], [METRICS[m] for m in args.metrics],
                       args.colorbar)
            figs.append((fig, os.path.join(args.out_dir, f"retrieval_{ds}_{'_'.join(args.metrics)}")))
        save_cropped(figs)
    else:
        for metric in args.metrics:
            fig = draw(df, [(ds, metric) for ds, _ in DATASETS], [dn for _, dn in DATASETS], args.colorbar)
            save_cropped([(fig, os.path.join(args.out_dir, f"retrieval_merged_{metric}"))])
    print(f"[save] {args.out_dir}")


if __name__ == "__main__":
    main()
