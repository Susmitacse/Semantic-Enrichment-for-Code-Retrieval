"""
Paper-style heatmaps (one figure per dataset x metric), standard colormaps.

Rows = methods, columns = retrievers. Two colour styles:
  - rdbu (default): colour = delta vs. code-only on the diverging RdBu map
    (blue = better, white = no change, red = worse; clipped at +/-0.3).
  - viridis: colour = score normalized within its retriever column (min -> max). Each cell shows the score + significance stars vs.
the code-only baseline (paired t-test, Bonferroni per retriever) and the delta
underneath; the best score per column is bold.

Retrieval: analysis/significance/ablation_heatmap/retrieval_significance.csv (to-do.txt point 3 columns)
Reranking: analysis/significance/reranking_vs_code_only/reranking_significance.csv (RERANK/ runs)

Usage:
    PYTHONPATH=. python analysis/plot_paper_heatmaps.py
    -> analysis/figures/retrieval_heatmaps/retrieval_<dataset>_<metric>.{png,pdf}
    (add --reranking for the reranking heatmaps)
"""

import argparse
import textwrap
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402

from analysis.make_ablation_table import row_order  # noqa: E402

DATASETS = {"apps": "APPS", "synthetic-text2sql": "Synthetic-Text2SQL"}
DATASET_FILE = {"apps": "apps", "synthetic-text2sql": "text2sql"}
RETRIEVERS = [("e5-base", "E5-Base"), ("bge-m3", "BGE-M3"), ("jina-code-0.5b", "Jina-Code"), ("bm25", "BM25")]
# First-stage retrieval heatmaps also include the two added code encoders (no reranking runs).
RETRIEVAL_RETRIEVERS = [("e5-base", "E5-Base"), ("bge-m3", "BGE-M3"), ("jina-code-0.5b", "Jina-Code"),
                        ("sfr-code-400m", "SFR-Code"), ("coderankembed", "CodeRankEmbed"), ("bm25", "BM25")]
METRICS = {"ndcg_cut_10": "NDCG@10", "recall_100": "Recall@100", "recall_1000": "Recall@1000", "ndcg_cut_3": "NDCG@3"}

# All reranking runs (RERANK/). Row label = reranker input; the first-stage
# representation is given in brackets unless it is Metadata + Code. Baseline =
# code retrieval + code-only reranking (the all-code pipeline).
HEATMAP_COLUMNS = {
    "apps": [
        ("baseline", "Code only"),
        ("field_what_it_does_plus_code", "What it does\n+ Code"),
        ("field_input_output_plus_code", "Input/Output\n+ Code"),
        ("field_query_variants_plus_code", "Query variants\n+ Code"),
        ("metadata_plus_code", "Metadata\n+ Code"),
        ("metadata_plus_code_with_tags", "Metadata +\nKeyword + Code"),
        ("rrf_metadata_code", "RRF (Metadata\n+ Code)"),
        ("metadata_only", "Metadata"),
        ("metadata_only_with_tags", "Metadata + Keyword"),
    ],
    "synthetic-text2sql": [
        ("baseline", "Code only"),
        ("field_what_it_does_plus_code", "What it does\n+ Code"),
        ("field_query_variants_plus_code", "Query variants\n+ Code"),
        ("field_database_elements_plus_code", "Database\nelements + Code"),
        ("field_operation_tags_plus_code", "Operation tags\n+ Code"),
        ("metadata_plus_code", "Metadata\n+ Code"),
        ("metadata_plus_code_with_tags", "Metadata +\nKeyword + Code"),
        ("rrf_metadata_code", "RRF (Metadata\n+ Code)"),
        ("metadata_only", "Metadata"),
        ("metadata_only_with_tags", "Metadata + Keyword"),
    ],
}

# Code-only reranker, different first-stage retrieval (RERANK/<ds>/code_prompt/).
RERANK_CODE_ONLY_COLUMNS = [
    ("baseline", "Code"),
    ("retr:metadata_code + rerank:code", "Metadata\n+ Code"),
    ("retr:metadata_tags_code + rerank:code", "Metadata +\nKeyword + Code"),
]

RERANK_ROWS = [
    ("baseline", "Code (code retrieval)"),
    ("retr:metadata_code + rerank:code", "Code"),
    ("retr:metadata_tags_code + rerank:code", "Code (Meta+Tags+Code retrieval)"),
    ("retr:metadata_code + rerank:code_metadata", "Code + Metadata"),
    ("retr:metadata_code + rerank:code_metadata_tags", "Code + Metadata + Tags"),
]

STYLES = {"rdbu": plt.get_cmap("RdBu"), "viridis": plt.get_cmap("viridis")}
DELTA_CLIP = 0.3
TEXT = "#0b0b0b"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
    "font.size": 9,
    "axes.edgecolor": "white",
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})


def matrix(sub: pd.DataFrame, rows, settings):
    """rows: [(csv method key or 'baseline', label)]; settings: [(csv setting, column label)]."""
    score = np.full((len(rows), len(settings)), np.nan)
    delta = np.full_like(score, np.nan)
    stars = [["" for _ in settings] for _ in rows]
    for j, (setting, _) in enumerate(settings):
        s = sub[sub.setting == setting]
        if not len(s):
            continue
        for i, (key, _) in enumerate(rows):
            if key == "baseline":
                score[i, j] = s.baseline_mean.iloc[0]
                continue
            r = s[s.method == key]
            if len(r):
                r = r.iloc[0]
                score[i, j], delta[i, j] = r["method_mean"], r["delta"]
                stars[i][j] = "*" if r["significant_at_0.05"] else ""  # single star = significant (p<.05, Bonferroni)
    return score, delta, stars


def draw(score, delta, stars, row_labels, col_labels, title, baseline_label, path, col_title, style="rdbu",
         canvas_cols=None):
    # landscape layout: retrievers become rows, methods become columns
    score, delta = score.T, delta.T
    stars = [list(r) for r in zip(*stars)]
    method_labels = [l if "\n" in l else textwrap.fill(l.replace("+", " + ").replace("  ", " "), 17, break_long_words=False) for l in row_labels]
    row_labels, col_labels = col_labels, method_labels
    n_rows, n_cols = score.shape
    if style == "rdbu":
        values = np.where(np.isnan(delta) & ~np.isnan(score), 0.0, delta)  # baseline row = no change
        norm = TwoSlopeNorm(vmin=-DELTA_CLIP, vcenter=0.0, vmax=DELTA_CLIP)
        shade = norm(np.clip(values, -DELTA_CLIP, DELTA_CLIP))
        dark = np.abs(shade - 0.5) > 0.33
    else:
        lo = np.nanmin(score, axis=1, keepdims=True)
        hi = np.nanmax(score, axis=1, keepdims=True)
        shade = (score - lo) / np.where(hi > lo, hi - lo, 1)
        dark = shade < 0.55  # viridis is dark at the low end

    fig, ax = plt.subplots(figsize=(1.65 * (canvas_cols or n_cols) + 4.0, 1.2 * n_rows + 3.6))
    im = ax.imshow(shade, cmap=STYLES[style], vmin=0, vmax=1, aspect="auto")

    # rows with no runs yet (all NaN) get no bold cell
    has_data = ~np.all(np.isnan(score), axis=1)
    best = np.where(has_data, np.nanargmax(np.where(has_data[:, None], score, 0.0), axis=1), -1)
    for i in range(n_rows):
        for j in range(n_cols):
            if np.isnan(score[i, j]):
                ax.text(j, i, "–", ha="center", va="center", color=TEXT, fontsize=31)
                continue
            color = "white" if dark[i, j] else TEXT
            weight = "bold" if best[i] == j else "normal"
            ax.text(j, i, f"{score[i, j]:.3f}{stars[i][j]}", ha="center", va="center",
                    fontsize=27, color=color, fontweight=weight)

    ax.set_xticks(range(n_cols))
    ax.set_xticklabels(col_labels, fontsize=28, linespacing=1.0, rotation=45, ha="left", va="bottom", rotation_mode="anchor", multialignment="left")
    ax.xaxis.tick_top()
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels(row_labels, fontsize=33)
    ax.set_ylabel(col_title, fontsize=30, labelpad=14)
    # thin white grid between cells
    ax.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=3)
    ax.tick_params(which="both", length=0)
    # no title: panels are labelled by sub-captions in the paper

    if style == "rdbu":
        ticks = [-DELTA_CLIP, -0.15, 0, 0.15, DELTA_CLIP]
        cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.03, ticks=[norm(t) for t in ticks])
        cb.ax.set_yticklabels([f"{t:+.2f}" if t else "0" for t in ticks], fontsize=8)
        cb.set_label("Δ vs. code-only (clipped at ±0.3)", fontsize=8)
    else:
        cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, ticks=[0, 1])
        cb.ax.set_yticklabels(["worst", "best"], fontsize=29)
    cb.outline.set_visible(False)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{path}.{ext}", dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--retrieval_csv", default="analysis/significance/ablation_heatmap/retrieval_significance.csv")
    parser.add_argument("--reranking_csv", default="analysis/significance/reranking_vs_code_only/reranking_significance.csv")
    parser.add_argument("--out_dir", default="analysis/figures/retrieval_heatmaps")
    parser.add_argument("--reranking", action="store_true", help="also draw the reranking heatmaps")
    parser.add_argument("--rerank_code_only", action="store_true",
                        help="draw only the code-only-reranker heatmaps (first-stage retrieval varies)")
    parser.add_argument("--rerank_code_only_csv",
                        default="analysis/significance/rerank_code_only/reranking_significance.csv")
    parser.add_argument("--styles", nargs="+", default=["viridis"], choices=list(STYLES))
    args = parser.parse_args()

    retr = pd.read_csv(args.retrieval_csv)
    rerank = pd.read_csv(args.reranking_csv)
    rerank = rerank[rerank.setting.str.startswith("RERANK final / ")].copy()
    rerank["setting"] = rerank.setting.str.replace("RERANK final / ", "", regex=False)

    if args.rerank_code_only:
        rc = pd.read_csv(args.rerank_code_only_csv)
        out = os.path.join("analysis/figures", "rerank_code_only_heatmaps")
        os.makedirs(out, exist_ok=True)
        for dataset in DATASETS:
            for metric in ["ndcg_cut_3", "ndcg_cut_10"]:
                sub = rc[(rc.dataset == dataset) & (rc.metric == metric)]
                score, delta, stars = matrix(sub, RERANK_CODE_ONLY_COLUMNS, [(rk, rn) for rk, rn in RETRIEVERS])
                draw(score, delta, stars, [l for _, l in RERANK_CODE_ONLY_COLUMNS], [rn for _, rn in RETRIEVERS],
                     "", "(baseline)", os.path.join(out, f"rerank_code_only_{DATASET_FILE[dataset]}_{metric}"),
                     "Retriever", "viridis", canvas_cols=len(RERANK_CODE_ONLY_COLUMNS) + 2)
        print(f"[save] {out}")
        return

    for style in args.styles:
        out = args.out_dir if len(args.styles) == 1 else os.path.join(args.out_dir, style)
        os.makedirs(out, exist_ok=True)
        for dataset, dname in DATASETS.items():
            # retrieval: the columns listed in to-do.txt point 3 (no code-only column;
            # code-only score is shown next to each retriever, deltas are vs. it)
            rows = HEATMAP_COLUMNS[dataset]
            for metric in ["ndcg_cut_10", "recall_100", "recall_1000"]:
                sub = retr[(retr.dataset == dataset) & (retr.metric == metric)]
                score, delta, stars = matrix(sub, rows, [(rk, rn) for rk, rn in RETRIEVAL_RETRIEVERS])
                ret_labels = []
                for rk, rn in RETRIEVAL_RETRIEVERS:
                    b = sub[sub.setting == rk]
                    ret_labels.append(rn)
                draw(score, delta, stars, [l for _, l in rows], ret_labels,
                     f"{dname}: retrieval {METRICS[metric]}", "(baseline)",
                     os.path.join(out, f"retrieval_{DATASET_FILE[dataset]}_{metric}"), "Retriever", style,
                     canvas_cols=max(len(c) for c in HEATMAP_COLUMNS.values()))

            for metric in (["ndcg_cut_3", "ndcg_cut_10"] if args.reranking else []):
                sub = rerank[(rerank.dataset == dataset) & (rerank.metric == metric)]
                settings = [(rk, rn) for rk, rn in RETRIEVERS]
                score, delta, stars = matrix(sub, RERANK_ROWS, settings)
                draw(score, delta, stars, [l for _, l in RERANK_ROWS], [rn for _, rn in RETRIEVERS],
                     f"{dname}: reranking {METRICS[metric]}", "(baseline)",
                     os.path.join(out, f"reranking_{DATASET_FILE[dataset]}_{metric}"), "First-stage retriever", style)
    print(f"[save] {args.out_dir}")


if __name__ == "__main__":
    main()
