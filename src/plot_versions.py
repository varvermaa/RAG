import matplotlib.pyplot as plt
import pandas as pd

from storage import fetch
from scorecard import CUISINE_METRICS, RECIPE_METRICS

VERSIONS = ["v2_g2", "v3_g2", "v4_g2_beta0.7"]
TICKS = ["v2: VANILLA RAG\nembedding only", "v3\n+ strict filter", "v4: HYBRID RAG\nembedding + BM25"]
COLORS = {"recall": "#257de0", "precision": "#f47230", "MAP": "#00b894", "MRR": "#6a4ce2"}
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def load_scores(k=5, path="log.jsonl"):
    df = pd.read_json(fetch(path), lines=True)
    df = df[(df["k"] == k) & df["version"].isin(VERSIONS)]
    return df.drop_duplicates(["version", "id"], keep="last")


def draw_panel(ax, df, title, metrics):
    scored = df.dropna(subset=list(metrics), how="all")
    table = scored.groupby("version")[list(metrics)].mean().rename(columns=metrics).loc[VERSIONS]
    x = range(len(VERSIONS))

    for row, name in enumerate(table.columns):
        ax.plot(
            x, table[name], color=COLORS[name], lw=2, marker="o", ms=8, mec="white", mew=1.5, clip_on=False
        )
        y = -0.27 - row * 0.075
        ax.plot(
            [-0.62, -0.5], [y, y], color=COLORS[name], lw=2, marker="o", ms=6, markevery=[1], clip_on=False
        )
        ax.text(-0.67, y, name, ha="right", va="center", color=INK, fontsize=10, clip_on=False)
        for i in x:
            ax.text(i, y, f"{table[name].iloc[i]:.3f}", ha="center", va="center", color=INK, fontsize=10)

    ax.set_title(f"{title} ({scored['id'].nunique()} questions)", loc="left", color=INK, fontsize=12)
    ax.set_xticks(list(x), TICKS, color=MUTED, fontsize=9.5)
    ax.set_xlim(-0.4, len(VERSIONS) - 0.6)
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.tick_params(length=0, labelcolor=MUTED)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)


def plot_versions(out="results/version_comparison.png"):
    df = load_scores()
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.6))
    fig.subplots_adjust(left=0.1, right=0.97, top=0.84, bottom=0.36, wspace=0.42)
    draw_panel(axes[0], df, "Right dish", RECIPE_METRICS)
    draw_panel(axes[1], df, "Right cuisine", CUISINE_METRICS)
    axes[0].set_ylabel("mean score, top 5 results", color=MUTED)
    fig.suptitle("Retrieval scores by version", x=0.1, ha="left", color=INK, fontsize=15)
    fig.savefig(out, dpi=150, facecolor="white")
    print(f"saved {out}")


if __name__ == "__main__":
    plot_versions()
