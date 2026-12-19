"""
Code only vs. Metadata + Code for the two added code encoders
(SFR-Code-400M, CodeRankEmbed), NDCG@10 / Recall@100 / Recall@1000, three views:

  1. heatmap   - rows = retriever x method, columns = metrics, one panel per
                 dataset; colour = delta vs. code-only (blue = better, red =
                 worse), text = score + significance stars.
  2. dumbbell  - per retriever, code-only -> metadata+code as two dots on a
                 line; one panel per dataset x metric.
  3. delta CI  - mean per-query difference (metadata+code - code-only) with a
                 95% paired t confidence interval; one panel per metric.

Scores and stars come from analysis/significance/ablation_heatmap/
retrieval_significance.csv (paired t-test, Bonferroni-corrected per retriever);
the confidence intervals are recomputed from the saved run files.

Usage:
    PYTHONPATH=. python analysis/plot_new_retrievers_code_vs_metadata.py
    -> analysis/figures/new_retrievers/{heatmap,dumbbell,delta_ci}.{png,pdf}
       analysis/figures/new_retrievers/delta_ci.csv
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402
from scipy import stats  # noqa: E402

from analysis.significance_testing import load_qrels, load_run, per_query_scores  # noqa: E402

DATASETS = [("apps", "APPS"), ("synthetic-text2sql", "Synthetic-Text2SQL")]
RETRIEVERS = [("sfr-code-400m", "SFR-Code-400M"), ("coderankembed", "CodeRank")]
METRICS = [("ndcg_cut_10", "NDCG@10"), ("recall_100", "Recall@100"), ("recall_1000", "Recall@1000")]
METHOD = "metadata_plus_code"

# reference palette: diverging blue <-> red around a neutral gray; ink tokens
BLUE, RED, NEUTRAL = "#1c5cab", "#c83a39", "#f0efec"
CODE_DOT, META_DOT = "#9ec5f4", "#1c5cab"  # before -> after: one hue, two shades
INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
DIVERGING = LinearSegmentedColormap.from_list("blue_red", [RED, NEUTRAL, BLUE])
DELTA_CLIP = 0.12

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
    "font.size": 10,
    "axes.edgecolor": INK_2,
    "axes.labelcolor": INK,
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})


def signed(d: float, nd: int) -> str:
    """Signed delta that never prints '-0.000'."""
    return f"{0.0:.{nd}f}" if round(d, nd) == 0 else f"{d:+.{nd}f}"


def load_rows(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df = df[df.setting.isin([r for r, _ in RETRIEVERS]) & (df.method == METHOD)]
    df = df[df.metric.isin([m for m, _ in METRICS])].copy()
    df["stars"] = df["stars"].fillna("")
    return df


def save(fig, out_dir: str, name: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out_dir, f"{name}.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def heatmap(df: pd.DataFrame, out_dir: str) -> None:
    norm = TwoSlopeNorm(vmin=-DELTA_CLIP, vcenter=0.0, vmax=DELTA_CLIP)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), constrained_layout=True)
    for ax, (ds, dname) in zip(axes, DATASETS):
        labels, delta, text = [], [], []
        for rk, rn in RETRIEVERS:
            sub = df[(df.dataset == ds) & (df.setting == rk)].set_index("metric")
            labels += [f"{rn}\nCode only", f"{rn}\nMetadata + Code"]
            delta.append([0.0 for _ in METRICS])
            text.append([f"{sub.loc[m, 'baseline_mean']:.4f}" for m, _ in METRICS])
            delta.append([sub.loc[m, "delta"] for m, _ in METRICS])
            text.append([f"{sub.loc[m, 'method_mean']:.4f}{sub.loc[m, 'stars']}\n({signed(sub.loc[m, 'delta'], 4)})"
                         for m, _ in METRICS])
        delta = np.array(delta)
        im = ax.imshow(norm(np.clip(delta, -DELTA_CLIP, DELTA_CLIP)), cmap=DIVERGING, vmin=0, vmax=1,
                       aspect="auto")
        for i in range(delta.shape[0]):
            for j in range(delta.shape[1]):
                dark = abs(norm(np.clip(delta[i, j], -DELTA_CLIP, DELTA_CLIP)) - 0.5) > 0.33
                ax.text(j, i, text[i][j], ha="center", va="center", fontsize=10,
                        color="white" if dark else INK)
        ax.set_xticks(range(len(METRICS)))
        ax.set_xticklabels([mn for _, mn in METRICS], fontsize=10.5)
        ax.xaxis.tick_top()
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels, fontsize=9.5)
        ax.set_title(dname, fontsize=12, pad=26)
        ax.set_xticks(np.arange(-0.5, len(METRICS), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(labels), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=3)
        ax.axhline(1.5, color="white", linewidth=7)  # separate the two retrievers
        ax.tick_params(which="both", length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    ticks = [-DELTA_CLIP, -0.06, 0, 0.06, DELTA_CLIP]
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02, ticks=[norm(t) for t in ticks])
    cb.ax.set_yticklabels([f"{t:+.2f}" if t else "0" for t in ticks], fontsize=8.5)
    cb.set_label("Δ vs. code-only (clipped at ±0.12)", fontsize=9)
    cb.outline.set_visible(False)
    save(fig, out_dir, "heatmap")


def dumbbell(df: pd.DataFrame, out_dir: str) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(12, 4.2), constrained_layout=True)
    for r, (ds, dname) in enumerate(DATASETS):
        for c, (mk, mn) in enumerate(METRICS):
            ax = axes[r, c]
            sub = df[(df.dataset == ds) & (df.metric == mk)].set_index("setting")
            lo = min(sub.baseline_mean.min(), sub.method_mean.min())
            hi = max(sub.baseline_mean.max(), sub.method_mean.max())
            pad = max(0.004, (hi - lo) * 0.35)
            for y, (rk, rn) in enumerate(RETRIEVERS):
                b, m, s = sub.loc[rk, "baseline_mean"], sub.loc[rk, "method_mean"], sub.loc[rk, "stars"]
                ax.plot([b, m], [y, y], color=GRID, linewidth=2.5, zorder=1, solid_capstyle="round")
                ax.scatter([b], [y], s=70, color=CODE_DOT, edgecolor="white", linewidth=1.5, zorder=2)
                ax.scatter([m], [y], s=70, color=META_DOT, edgecolor="white", linewidth=1.5, zorder=3)
                ax.annotate(f"{m:.4f}{s}", (m, y), xytext=(0, 9), textcoords="offset points",
                            ha="center", fontsize=8.5, color=INK)
            left, right = max(0.0, lo - pad), min(hi + pad, 1.0 + pad * 0.1)  # scores never exceed 1
            ax.set_xlim(left, right)
            ax.set_xticks([t for t in ax.get_xticks() if left <= t <= min(right, 1.0) + 1e-9])
            ax.set_ylim(-0.7, len(RETRIEVERS) - 0.3)
            ax.set_yticks(range(len(RETRIEVERS)))
            ax.set_yticklabels([rn for _, rn in RETRIEVERS] if c == 0 else [], fontsize=9.5)
            ax.grid(axis="x", color=GRID, linewidth=0.8)
            ax.set_axisbelow(True)
            ax.tick_params(length=0, labelsize=8.5)
            for side in ("top", "right", "left"):
                ax.spines[side].set_visible(False)
            ax.set_title(f"{dname} - {mn}", fontsize=10, color=INK)
    handles = [plt.Line2D([], [], marker="o", linestyle="", markersize=8, color=CODE_DOT, label="Code only"),
               plt.Line2D([], [], marker="o", linestyle="", markersize=8, color=META_DOT, label="Metadata + Code")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.07),
               fontsize=9.5)
    save(fig, out_dir, "dumbbell")


def delta_ci(df: pd.DataFrame, out_dir: str) -> pd.DataFrame:
    rows = []
    for ds, dname in DATASETS:
        qrels = load_qrels(ds)
        for rk, rn in RETRIEVERS:
            r0 = df[(df.dataset == ds) & (df.setting == rk)].iloc[0]
            metrics = [m for m, _ in METRICS]
            base = per_query_scores(load_run(r0.baseline_path), qrels, metrics)
            meth = per_query_scores(load_run(r0.method_path), qrels, metrics)
            for mk, mn in METRICS:
                qids = sorted(set(base[mk]) & set(meth[mk]))
                d = np.array([meth[mk][q] - base[mk][q] for q in qids])
                se = d.std(ddof=1) / np.sqrt(len(d))
                h = stats.t.ppf(0.975, len(d) - 1) * se if se > 0 else 0.0
                star = df[(df.dataset == ds) & (df.setting == rk) & (df.metric == mk)].stars.iloc[0]
                rows.append({"dataset": ds, "retriever": rn, "metric": mn, "n": len(d), "mean_delta": d.mean(),
                             "ci_low": d.mean() - h, "ci_high": d.mean() + h, "stars": star})
    ci = pd.DataFrame(rows)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), sharey=True, constrained_layout=True)
    ylabels = [f"{rn} · {dname}" for ds, dname in DATASETS for _, rn in RETRIEVERS]
    for ax, (_, mn) in zip(axes, METRICS):
        sub = ci[ci.metric == mn]
        for y, (ds, dname) in enumerate([(ds, dn) for ds, dn in DATASETS for _ in RETRIEVERS]):
            rn = RETRIEVERS[y % len(RETRIEVERS)][1]
            r = sub[(sub.dataset == ds) & (sub.retriever == rn)].iloc[0]
            sig = bool(r.stars)
            color = (BLUE if r.mean_delta > 0 else RED) if sig else INK_2
            ax.plot([r.ci_low, r.ci_high], [y, y], color=color, linewidth=2, solid_capstyle="round")
            ax.scatter([r.mean_delta], [y], s=55, color=color if sig else "white", edgecolor=color,
                       linewidth=1.5, zorder=3)
            ax.annotate(f"{signed(r.mean_delta, 4)}{r.stars}", (r.ci_high, y), xytext=(6, -3),
                        textcoords="offset points", fontsize=8.5, color=INK)
        ax.axvline(0, color=INK_2, linewidth=1)
        ax.set_yticks(range(len(ylabels)))
        ax.set_yticklabels(ylabels, fontsize=9)
        ax.invert_yaxis()
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, labelsize=8.5)
        lo, hi = sub.ci_low.min(), sub.ci_high.max()
        span = hi - min(lo, 0)
        ax.set_xlim(min(lo, 0) - 0.08 * span, hi + 0.45 * span)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.set_title(f"Δ {mn}", fontsize=10.5, color=INK)
        ax.set_xlabel("Metadata + Code − Code only", fontsize=9)
    save(fig, out_dir, "delta_ci")
    ci.to_csv(os.path.join(out_dir, "delta_ci.csv"), index=False)
    return ci


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--csv", default="analysis/significance/ablation_heatmap/retrieval_significance.csv")
    parser.add_argument("--out_dir", default="analysis/figures/new_retrievers")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    df = load_rows(args.csv)
    heatmap(df, args.out_dir)
    dumbbell(df, args.out_dir)
    print(delta_ci(df, args.out_dir).round(4).to_string(index=False))
    print(f"[save] {args.out_dir}/{{heatmap,dumbbell,delta_ci}}.{{png,pdf}}")


if __name__ == "__main__":
    main()
