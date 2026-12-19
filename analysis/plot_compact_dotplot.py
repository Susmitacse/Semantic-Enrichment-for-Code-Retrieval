"""
Compact alternative to the retrieval heatmaps: one dot plot per dataset,
side by side at LNCS text width. Rows = the 6 first-stage retrievers; on each
row a gray ring marks code-only retrieval and three coloured markers, all on the
retriever's line, mark Metadata (square), Metadata + Code (triangle) and
RRF (Code, Metadata) (diamond). Filled marker = significantly different from
code-only (paired t-test, Bonferroni per retriever, p < .05); hollow = not
significant.

Usage:
    PYTHONPATH=. python analysis/plot_compact_dotplot.py [--metric ndcg_cut_10]
    -> analysis/figures/compact_dotplot/dotplot_<metric>.{pdf,png}
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

DATASETS = [("apps", "APPS"), ("synthetic-text2sql", "Synthetic-Text2SQL")]
RETRIEVERS = [("bm25", "BM25"), ("e5-base", "E5-Base"), ("bge-m3", "BGE-M3"), ("coderankembed", "CodeRank"),
              ("sfr-code-400m", "SFR-Code"), ("jina-code-0.5b", "Jina-Code")]
# first three categorical slots of the reference palette (validated all-pairs)
# (csv key, label, colour, marker, size); distinct shapes so overlapping markers stay readable
METHODS = [("metadata_only", "Metadata", "#eb6834", "s", 15),
           ("metadata_plus_code", "Metadata + Code", "#2a78d6", "^", 20),
           ("rrf_metadata_code", "RRF (Code, Metadata)", "#1baf7a", "D", 13)]
METRICS = {"ndcg_cut_10": "NDCG@10", "recall_100": "Recall@100", "recall_1000": "Recall@1000"}
CODE_RING, INK, INK_2, GRID = "#52514e", "#0b0b0b", "#52514e", "#e4e3df"
TEXT_WIDTH_IN = 12.2 / 2.54  # LNCS \textwidth

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
    "font.size": 7,
    "axes.edgecolor": INK_2,
    "xtick.color": INK_2,
    "ytick.color": INK,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})


def draw(df: pd.DataFrame, metric: str, out_dir: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, 1.95), sharey=True, constrained_layout=True)
    for ax, (ds, dname) in zip(axes, DATASETS):
        sub = df[(df.dataset == ds) & (df.metric == metric)]
        for y, (rk, _) in enumerate(RETRIEVERS):
            r = sub[sub.setting == rk]
            if r.empty:
                continue
            base = r.baseline_mean.iloc[0]
            vals = [base]
            for mk, _, color, marker, size in METHODS:
                m = r[r.method == mk]
                if m.empty:
                    continue
                m = m.iloc[0]
                vals.append(m.method_mean)
                sig = bool(m["significant_at_0.05"])
                ax.scatter(m.method_mean, y, s=size, marker=marker, zorder=3, linewidth=1.0, alpha=0.9,
                           color=color if sig else "white", edgecolor=color)
            ax.plot([min(vals), max(vals)], [y, y], color=GRID, linewidth=2.5, zorder=1, solid_capstyle="round")
            ax.scatter(base, y, s=26, marker="o", facecolor="white", edgecolor=CODE_RING, linewidth=1.2, zorder=2)
        ax.set_yticks(range(len(RETRIEVERS)))
        ax.set_yticklabels([rn for _, rn in RETRIEVERS])
        ax.set_ylim(-0.6, len(RETRIEVERS) - 0.4)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xticklabels(["0", ".25", ".50", ".75", "1"])
        ax.grid(axis="x", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=2)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.set_title(f"{dname} - {METRICS[metric]}", fontsize=7.5, color=INK, pad=3)
    handles = [plt.Line2D([], [], marker="o", linestyle="", markersize=4.5, markerfacecolor="white",
                          markeredgecolor=CODE_RING, label="Code only")]
    handles += [plt.Line2D([], [], marker=mk, linestyle="", markersize=4, color=c, label=l)
                for _, l, c, mk, _ in METHODS]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.1),
               fontsize=6.8, handletextpad=0.2, columnspacing=1.2)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"dotplot_{metric}.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--csv", default="analysis/significance/ablation_heatmap/retrieval_significance.csv")
    parser.add_argument("--out_dir", default="analysis/figures/compact_dotplot")
    parser.add_argument("--metrics", nargs="+", default=list(METRICS))
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    df = pd.read_csv(args.csv)
    for metric in args.metrics:
        draw(df, metric, args.out_dir)
    print(f"[save] {args.out_dir}/dotplot_{{{','.join(args.metrics)}}}.{{pdf,png}}")


if __name__ == "__main__":
    main()
