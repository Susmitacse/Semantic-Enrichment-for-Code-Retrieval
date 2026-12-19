"""
Fig. 3: first-stage retrieval heatmaps (nDCG@10 and Recall@100), one figure
per dataset. Rows = retrievers, columns = document representations.

Colour = score scaled within each retriever (viridis, yellow = best; a row whose
scores span less than MIN_RANGE is not stretched over the whole colormap);
bold = best per retriever; * = significantly different from Code (paired
t-test, Bonferroni per retriever, p < .05).

Column labels: C = code, D = description, T = tags; W, IO, Q, DB, OT = a single
description field (What it does, Input/Output, Query variants, Database
elements, Operation tags) + code; RRF = fusion of the code and description
rankings.

Usage (after analysis/retrieval_significance.py):
    python -m analysis.plot_fig3_heatmap
    -> analysis/figures/fig3_<dataset>_ndcg_cut_10_recall_100.{pdf,png}
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.transforms import Bbox  # noqa: E402

DATASETS = [("apps", "APPS"), ("synthetic-text2sql", "Synthetic-Text2SQL")]
RETRIEVERS = [("e5-base", "E5-Base"), ("bge-m3", "BGE-M3"), ("jina-code", "Jina-Code"),
              ("coderankembed", "CodeRank"), ("bm25", "BM25")]
METRICS = {"ndcg_cut_10": "nDCG@10", "recall_100": "Recall@100", "recall_1000": "Recall@1000"}

# Columns per dataset: retrieval mode (or the code-only "baseline") -> short label
HEATMAP_COLUMNS = {
    "apps": ["baseline", "field_what_it_does_plus_code", "field_input_output_plus_code",
             "field_query_variants_plus_code", "metadata_plus_code", "metadata_plus_code_with_tags",
             "rrf_metadata_code", "metadata_only", "metadata_only_with_tags"],
    "synthetic-text2sql": ["baseline", "field_what_it_does_plus_code", "field_query_variants_plus_code",
                           "field_database_elements_plus_code", "field_operation_tags_plus_code",
                           "metadata_plus_code", "metadata_plus_code_with_tags", "rrf_metadata_code",
                           "metadata_only", "metadata_only_with_tags"],
}
SHORT = {
    "baseline": "C",
    "field_what_it_does_plus_code": "WC",
    "field_input_output_plus_code": "IOC",
    "field_query_variants_plus_code": "QC",
    "field_database_elements_plus_code": "DBC",
    "field_operation_tags_plus_code": "OTC",
    "metadata_plus_code": "DC",
    "metadata_plus_code_with_tags": "DTC",
    "rrf_metadata_code": "RRF",
    "metadata_only": "D",
    "metadata_only_with_tags": "DT",
}

TEXT_WIDTH_IN = 12.2 / 2.54  # LNCS \textwidth
LEFT_IN, TOP_IN, BOTTOM_IN, RIGHT_IN = 0.50, 0.34, 0.16, 0.40
GAP_CELLS = 1  # space between neighbouring heatmaps, in cell widths
CBAR_X_IN, CBAR_W_IN = 0.10, 0.07  # colour bar offset into / width within the right margin
MAX_COLS = max(len(c) for c in HEATMAP_COLUMNS.values())  # all figures share one page size
FONT = 4.9
MIN_RANGE = 0.05  # smallest score range stretched over the full colormap
TEXT = "#0b0b0b"

plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix"})


def matrix(sub: pd.DataFrame, rows, settings):
    """Scores, deltas and significance stars: rows = representations, columns = retrievers."""
    score = np.full((len(rows), len(settings)), np.nan)
    delta = np.full_like(score, np.nan)
    stars = [["" for _ in settings] for _ in rows]
    for j, (setting, _) in enumerate(settings):
        s = sub[sub.setting == setting]
        if not len(s):
            continue
        for i, key in enumerate(rows):
            if key == "baseline":
                score[i, j] = s.baseline_mean.iloc[0]
                continue
            r = s[s.method == key]
            if len(r):
                r = r.iloc[0]
                score[i, j], delta[i, j] = r["method_mean"], r["delta"]
                stars[i][j] = "*" if r["significant_at_0.05"] else ""
    return score, delta, stars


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
        ax.set_xticklabels([SHORT[key] for key in rows], fontsize=FONT + 0.4, rotation=40, ha="left",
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
    parser.add_argument("--csv", default="analysis/results/fig3_retrieval_significance.csv")
    parser.add_argument("--out_dir", default="analysis/figures")
    parser.add_argument("--metrics", nargs="+", default=["ndcg_cut_10", "recall_100"])
    parser.add_argument("--no_colorbar", dest="colorbar", action="store_false")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    df = pd.read_csv(args.csv)
    figs = []
    for ds, _ in DATASETS:
        fig = draw(df, [(ds, m) for m in args.metrics], [METRICS[m] for m in args.metrics], args.colorbar)
        figs.append((fig, os.path.join(args.out_dir, f"fig3_{ds}_{'_'.join(args.metrics)}")))
    save_cropped(figs)  # same page size, so (a) and (b) can be stacked
    print(f"[save] {args.out_dir}/fig3_*")


if __name__ == "__main__":
    main()
