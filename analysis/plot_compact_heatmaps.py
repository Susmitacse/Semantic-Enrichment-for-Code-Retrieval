"""
Compact retrieval heatmaps for a 2x2 sub-figure grid in a narrow (LNCS) page:
each panel is drawn at its printed size (0.49 \\textwidth of LNCS ~= 6 cm), so
the font sizes here are the sizes on paper. Short column labels (defined in the
figure caption), scores without the leading zero, no colour bar or axis titles.

Colour = score scaled within each retriever (viridis, yellow = best); bold =
best per retriever; * = significant difference from code-only (paired t-test,
Bonferroni per retriever, p < .05).

Usage:
    PYTHONPATH=. python analysis/plot_compact_heatmaps.py
    -> analysis/figures/retrieval_heatmaps/retrieval_<dataset>_<metric>.{pdf,png}
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from analysis.plot_paper_heatmaps import DATASET_FILE, DATASETS, HEATMAP_COLUMNS, matrix  # noqa: E402

PANEL_WIDTH_IN = 0.49 * 12.2 / 2.54  # 0.49 \textwidth of LNCS (12.2 cm)
HEADER_IN = 0.29
LABEL_FONT = 6.8  # retriever names and column headers
LEFT_IN = 0.46    # room for retriever names

# Column letters (defined in the figure caption): C = code, D = semantic
# description, T = tags, W = what it does, IO = input/output, Q = query
# variants, DB = database elements, OT = operation tags. Letters are
# concatenated without "+" (e.g. DTC = description + tags + code).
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
RETRIEVERS = [("e5-base", "e5-base"), ("bge-m3", "bge-m3"), ("jina-code-0.5b", "jina-code"), ("bm25", "BM25")]
METRICS = ["ndcg_cut_10", "recall_100"]
FONT = 5.8
TEXT = "#0b0b0b"

# Times-style font (matches LNCS body text) and much narrower than DejaVu
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix"})


def fmt(v: float) -> str:
    return f"{v:.3f}".lstrip("0") if v < 1 else f"{v:.2f}"


def draw(score, stars, col_labels, row_labels, path):
    n_rows, n_cols = score.shape
    lo = np.nanmin(score, axis=1, keepdims=True)
    hi = np.nanmax(score, axis=1, keepdims=True)
    shade = (score - lo) / np.where(hi > lo, hi - lo, 1)
    best = np.nanargmax(score, axis=1)

    # square cells: row height = column width
    cell = (PANEL_WIDTH_IN - LEFT_IN) / n_cols
    fig_h = n_rows * cell + HEADER_IN
    fig = plt.figure(figsize=(PANEL_WIDTH_IN, fig_h))
    left = LEFT_IN / PANEL_WIDTH_IN
    ax = fig.add_axes([left, 0, 1 - left, n_rows * cell / fig_h])
    ax.imshow(shade, cmap="viridis", vmin=0, vmax=1, aspect="auto")

    for i in range(n_rows):
        for j in range(n_cols):
            if np.isnan(score[i, j]):
                continue
            color = "white" if shade[i, j] < 0.55 else TEXT
            ax.text(j, i, fmt(score[i, j]) + stars[i][j], ha="center", va="center", fontsize=FONT,
                    color=color, fontweight="bold" if best[i] == j else "normal")

    ax.set_xticks(range(n_cols))
    # two-line headers ("DT" over "C") so 10 columns fit without overlap
    ax.set_xticklabels(col_labels, fontsize=LABEL_FONT, linespacing=0.95,
                       rotation=45, ha="left", va="bottom", rotation_mode="anchor")
    ax.xaxis.tick_top()
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels(row_labels, fontsize=LABEL_FONT)
    ax.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.6)
    ax.tick_params(which="both", length=0, pad=1.5)
    for s in ax.spines.values():
        s.set_visible(False)

    for ext in ("pdf", "png"):
        fig.savefig(f"{path}.{ext}", dpi=600, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--retrieval_csv", default="analysis/significance/ablation_heatmap/retrieval_significance.csv")
    parser.add_argument("--out_dir", default="analysis/figures/retrieval_heatmaps")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    df = pd.read_csv(args.retrieval_csv)
    for dataset in DATASETS:
        cols = HEATMAP_COLUMNS[dataset]
        for metric in METRICS:
            sub = df[(df.dataset == dataset) & (df.metric == metric)]
            score, _, stars = matrix(sub, cols, [(rk, rn) for rk, rn in RETRIEVERS])
            stars = [["*" if s else "" for s in row] for row in stars]
            draw(score.T, [list(r) for r in zip(*stars)], [l for _, l in cols],
                 [rn for _, rn in RETRIEVERS],
                 os.path.join(args.out_dir, f"retrieval_{DATASET_FILE[dataset]}_{metric}"))
    print(f"[save] {args.out_dir}")


if __name__ == "__main__":
    main()
