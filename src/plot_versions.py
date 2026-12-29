import matplotlib.pyplot as plt

from config import CONFIG, SETTINGS
from scorecard import CUISINE_METRICS, RECIPE_METRICS, load_log

VERSIONS = SETTINGS["evaluation"]["chart_versions"]
FEATURES = SETTINGS["evaluation"]["chart_features"]  # row of the table under the chart -> the versions that use it
COLORS = {"recall": "#257de0", "precision": "#f47230", "MAP": "#00b894", "MRR": "#6a4ce2"}
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def load_scores(k=CONFIG["recipe_search"]["k"]):
    df = load_log()
    df = df[(df["k"] == k) & df["version"].isin(VERSIONS)]
    return df.drop_duplicates(["version", "id"], keep="last")


def draw_features(ax, names):
    # one row per feature, with a tick under each version that uses it. names are only written on the left chart
    # sorted by the first version that has the feature, then by how many versions kept it
    rows = sorted(FEATURES.items(), key=lambda item: (VERSIONS.index(item[1][0]), -len(item[1])))
    for row, (feature, used_in) in enumerate(rows):
        y = -0.13 - row * 0.06
        if names:
            ax.text(-0.5, y, feature, ha="right", va="center", color=INK, fontsize=10)
        ax.plot([-0.4, len(VERSIONS) - 0.6], [y - 0.03] * 2, color=GRID, lw=0.8, clip_on=False)
        for version in used_in:
            ax.text(VERSIONS.index(version), y, "\u2713", ha="center", va="center", color=INK, fontsize=13)


def draw_panel(ax, df, title, metrics, names=False):
    scored = df.dropna(subset=list(metrics), how="all")
    table = scored.groupby("version")[list(metrics)].mean().rename(columns=metrics).loc[VERSIONS]
    x = range(len(VERSIONS))

    for row, name in enumerate(table.columns):
        ax.plot(
            x, table[name], color=COLORS[name], lw=2, marker="o", ms=8, mec="white", mew=1.5, clip_on=False
        )
        y = -0.17 - (len(FEATURES) + row) * 0.06
        ax.plot(
            [-0.62, -0.5], [y, y], color=COLORS[name], lw=2, marker="o", ms=6, markevery=[1], clip_on=False
        )
        ax.text(-0.67, y, name, ha="right", va="center", color=INK, fontsize=10, clip_on=False)
        for i in x:
            ax.text(i, y, f"{table[name].iloc[i]:.3f}", ha="center", va="center", color=INK, fontsize=10)

    ax.set_title(f"{title} ({scored['id'].nunique()} questions)", loc="left", color=INK, fontsize=12)
    draw_features(ax, names)
    ax.set_xticks(list(x), [version.split("_")[0] for version in VERSIONS], fontsize=11, weight="bold")
    ax.set_xlim(-0.4, len(VERSIONS) - 0.6)
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.tick_params(length=0, labelcolor=MUTED)
    ax.tick_params(axis="x", labelcolor=INK)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)


def plot_versions(out="results/version_comparison.png"):
    df = load_scores()
    fig, axes = plt.subplots(1, 2, figsize=(15, 11))
    fig.subplots_adjust(left=0.27, right=0.98, top=0.9, bottom=0.49, wspace=0.32)
    draw_panel(axes[0], df, "Right dish", RECIPE_METRICS, names=True)
    draw_panel(axes[1], df, "Right cuisine", CUISINE_METRICS)
    axes[0].set_ylabel("mean score, top 5 results", color=MUTED)
    fig.suptitle("Retrieval scores by version", x=0.27, ha="left", color=INK, fontsize=15)
    fig.savefig(out, dpi=150, facecolor="white")
    print(f"saved {out}")


if __name__ == "__main__":
    plot_versions()
