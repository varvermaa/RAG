# TranslatedIngredients -> clean ingredient names, "1 pinch Asafoetida (hing)" -> "asafoetida (hing)"
# run once: uv run --no-project --python 3.13 --with ingredient-parser-nlp python src/build_ingredient_names.py
import json
from collections import defaultdict

from ingredient_parser import parse_ingredient

from config import ROOT, SETTINGS

FILES = SETTINGS["files"]

with open(ROOT / FILES["recipes"]["local"], encoding="utf-8") as f:
    recipes = json.load(f)

lines = defaultdict(set)  # ingredient line -> the recipes that use it
for i, recipe in enumerate(recipes):
    for line in recipe["TranslatedIngredients"].split(","):
        if line.strip():
            lines[line.strip()].add(i)

names = defaultdict(set)  # clean name -> the recipes that use it
for line, used_in in lines.items():
    for name in parse_ingredient(line, separate_names=True).name:
        names[name.text.lower().strip()] |= used_in

rows = [{"name": name, "recipes": sorted(used_in)} for name, used_in in sorted(names.items()) if name]
with open(ROOT / FILES["ingredient_names"]["local"], "w", encoding="utf-8") as f:
    f.write("[\n" + ",\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n]\n")
print(f"{len(lines)} lines -> {len(rows)} names, from {len(recipes)} recipes")
print(f"recipes with no name: {len(recipes) - len(set().union(*names.values()))}")
