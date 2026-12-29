# draws the pipeline with the values it runs with, read from settings.json and retrieval_config.json
# run: uv run --with matplotlib src/plot_architecture.py
import json
import textwrap

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from config import CONFIG, MODELS, SETTINGS
from storage import fetch

INK, MUTED, LINE = "#191919", "#666666", "#9a9a9a"
BLUE, ORANGE, GREEN, PURPLE, GRAY = "#e3effc", "#fdeadf", "#dcf5ee", "#ebe6fb", "#f3f3f3"
STEPS = {  # block of retrieval_config.json -> title of its card
    "ingredients_included": "Wanted ingredients",
    "ingredients_excluded": "Excluded ingredients",
    "cuisine_included": "Wanted cuisines",
    "cuisine_excluded": "Excluded cuisines",
}
FILTERS = ["time limit", "wanted\ningredients", "excluded\ningredients", "wanted\ncuisines", "excluded\ncuisines"]


def count(name):
    with open(fetch(name), encoding="utf-8") as f:
        return f"{len(json.load(f)):,}"


def box(ax, x, y, w, h, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.8", fc=color, ec=LINE, lw=1))


def arrow(ax, start, end):
    ax.annotate("", xy=end, xytext=start, arrowprops={"arrowstyle": "-|>", "color": INK, "lw": 1.5, "shrinkA": 0, "shrinkB": 0})


def text(ax, x, y, words, size=10, color=INK, ha="center", weight="normal"):
    ax.text(x, y, words, fontsize=size, color=color, ha=ha, va="center", weight=weight, linespacing=1.4)


def levers(step):
    c = "not used" if step["rrf_c"] is None else step["rrf_c"]
    return f"beta {step['beta']}   |   c {c}   |   K {step['k']}"


def plot_architecture(out="results/architecture.png"):
    fig, ax = plt.subplots(figsize=(14, 14))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.98, bottom=0.02)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    model = f"{MODELS['llm']}, {MODELS['reasoning_effort']} reasoning"
    search = CONFIG["recipe_search"]

    version = SETTINGS["evaluation"]["version"].split("_")[0]
    text(ax, 3, 97.5, f"How {version} answers a question", 17, ha="left", weight="bold")

    box(ax, 30, 89.5, 40, 5, GRAY)
    text(ax, 50, 92, '"Punjabi paneer curry without cashews, under 60 minutes"', 10)
    arrow(ax, (50, 89.5), (50, 86.5))

    box(ax, 3, 79, 94, 7.5, PURPLE)
    text(ax, 5, 84.4, "1. LLM reads the question", 12, ha="left", weight="bold")
    text(ax, 95, 84.4, model, 10, ha="right", weight="bold")
    text(ax, 5, 81.2, "Output: search text, time limit, wanted and excluded ingredients (with synonyms), wanted and excluded cuisines", ha="left")
    arrow(ax, (50, 79), (50, 76))

    box(ax, 3, 52, 94, 24, "white")
    text(ax, 5, 73.8, "2. Match the words to the names in the data", 12, ha="left", weight="bold")
    text(ax, 95, 73.8, f"{count('ingredient_names')} ingredient names, {count('cuisine_names')} cuisine names", 10, ha="right", weight="bold")
    for i, (name, title) in enumerate(STEPS.items()):
        step, x = CONFIG[name], 5 + i * 22.67
        box(ax, x, 54, 22, 17.5, BLUE if name.startswith("ingredients") else GREEN)
        text(ax, x + 11, 69.6, title, 11, weight="bold")
        text(ax, x + 11, 66.6, textwrap.fill(step["method"], 26), 9.5)
        text(ax, x + 11, 63.2, levers(step), 10, weight="bold")
        text(ax, x + 11, 61.2, f"K is for {step['k_applies_to']}", 9)
        text(ax, x + 11, 57.2, textwrap.fill(step["status"], 34), 8.5, MUTED)
    arrow(ax, (50, 52), (50, 49))

    box(ax, 3, 36.5, 94, 12.5, "white")
    text(ax, 5, 46.8, "3. Hard filters, one after another", 12, ha="left", weight="bold")
    text(ax, 95, 46.8, f"{count('recipes')} recipes in, only the matching ones left", 10, ha="right", weight="bold")
    for i, name in enumerate(FILTERS):
        x = 5 + i * 18.5
        box(ax, x, 38.3, 16, 6, ORANGE)
        text(ax, x + 8, 41.3, name)
        if i:
            arrow(ax, (x - 2.5, 41.3), (x, 41.3))
    arrow(ax, (50, 36.5), (50, 33.5))

    box(ax, 3, 15, 94, 18.5, "white")
    text(ax, 5, 31.3, "4. Hybrid search over the recipes that are left", 12, ha="left", weight="bold")
    text(ax, 95, 31.3, levers(search), 10, ha="right", weight="bold")
    for y, title, detail in [
        (24.2, "Search by meaning", f"{MODELS['embedding']}\nweight {search['beta']}, top {search['pool']}"),
        (17, "Search by keywords", f"BM25\nweight {1 - search['beta']:.1f}, top {search['pool']}"),
    ]:
        box(ax, 5, y, 42, 5.6, BLUE)
        text(ax, 7, y + 2.8, title, 11, ha="left", weight="bold")
        text(ax, 45, y + 2.8, detail, 9.5, ha="right")
        arrow(ax, (47, y + 2.8), (55, 23.4 + (y - 20.6) * 0.5))
    box(ax, 55, 18.5, 40, 9.8, BLUE)
    text(ax, 75, 25.8, "Reciprocal rank fusion", 11, weight="bold")
    text(ax, 75, 22.8, f"points = weight / ({search['rrf_c']} + rank), keep the top {search['k']}")
    text(ax, 75, 20.1, search["status"], 8.5, MUTED)
    arrow(ax, (50, 15), (50, 12))

    box(ax, 3, 5.5, 94, 6.5, PURPLE)
    text(ax, 5, 8.7, "5. LLM writes the answer", 12, ha="left", weight="bold")
    text(ax, 50, 8.7, f"only from the {search['k']} recipes found")
    text(ax, 95, 8.7, model, 10, ha="right", weight="bold")

    text(ax, 3, 2.5, "beta = weight of the embedding, the rest goes to BM25 (1 = embedding only).  c = rank fusion constant.  K = how many names or recipes are kept.", 9.5, MUTED, ha="left")
    fig.savefig(out, dpi=150, facecolor="white")
    print(f"saved {out}")


if __name__ == "__main__":
    plot_architecture()
