# question -> metadata LLM -> words -> closest names in our data: which beta, c (RRF constant) and K are best?
# run: .venv/bin/python src/tune.py                       (cuisine and ingredients: best beta and c for each K)
#      .venv/bin/python src/tune.py cuisine               (only cuisine, or only ingredient)
#      .venv/bin/python src/tune.py cuisine matrix        (the metrics for every beta, c and K)
#      .venv/bin/python src/tune.py "your own question"   (its metadata and closest names)
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from config import CONFIG, SETTINGS
from generate import extract_filters
from ingest import cuisine_text
from metrics import (
    average_precision_at_k,
    cuisine_average_precision_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank_at_k,
)
from retrieve import hybrid_search, names_index, rank_both, reciprocal_rank_fusion
from storage import fetch

KS = SETTINGS["tuning"]["k"]
BETAS = SETTINGS["tuning"]["betas"]  # 0 = only BM25, 1 = only embedding
CS = SETTINGS["tuning"]["rrf_c"]
METRICS = ["precision", "recall", "MRR", "MAP"]


def read(name):
    with open(fetch(name), encoding="utf-8") as f:
        return json.load(f)


def ask_llm(golden):
    with ThreadPoolExecutor(10) as pool:
        return zip(golden, pool.map(extract_filters, [q["question"] for q in golden]))


def cuisine_cases():
    # (included or excluded, words, correct names): the golden questions after the LLM, plus the golden cuisine words
    cases = []
    for q, f in ask_llm(read("golden_cuisine_questions")):
        cases += [("included", f.cuisine_type, q["cuisines"]), ("excluded", f.excluded_cuisines, q["excluded_cuisines"])]
    cases += [("included", [w["word"]], w["labels"]) for w in read("golden_cuisines")]
    return [(side, words, [cuisine_text(c) for c in labels]) for side, words, labels in cases if labels]


def ingredient_cases():
    # one case per ingredient. correct = every name that contains a golden word, "chicken" -> "boneless chicken"
    golden = read("golden_filters")
    golden = [q for q in golden if q["expected"]["key_ingredients"] or q["expected"]["excluded_ingredients"]]
    cases = []
    for q, f in ask_llm(golden):
        for side, field in [("included", "key_ingredients"), ("excluded", "excluded_ingredients")]:
            for expected in q["expected"][field]:
                pattern = "|".join(rf"\b{re.escape(w.lower())}(e?s)?\b" for w in expected)
                correct = [name for name in names_index("ingredient")["ids"] if re.search(pattern, name)]
                # the LLM group for this ingredient is the one that shares a word with it
                words = next((g for g in getattr(f, field) if {w.lower() for w in g} & set(expected)), [])
                if correct:
                    cases.append((side, words, correct))
    return cases


def recipes(kind, names):
    return set().union(*(names_index(kind)["urls"][name] for name in names))


def score(kind, found, correct, k):
    top = found[:k]
    if kind == "cuisine":
        recall, average = recall_at_k(top, correct), average_precision_at_k(top, correct)
    else:  # an ingredient has dozens of correct names, so count the share of the right RECIPES that is reached
        right = recipes(kind, correct)
        recall = len(recipes(kind, top) & right) / len(right)
        average = cuisine_average_precision_at_k(found, correct, k, len(correct))
    return {
        "precision": precision_at_k(top, correct, k),
        "recall": recall,
        "MRR": reciprocal_rank_at_k(top, correct),
        "MAP": average,
    }


def score_grid(kind):
    # every golden case x beta x c x K
    rows = []
    for i, (side, words, correct) in enumerate(cuisine_cases() if kind == "cuisine" else ingredient_cases()):
        semantic, keyword = rank_both(words, names_index(kind)) if words else ([], [])
        for beta in BETAS:
            for c in CS:
                found = list(reciprocal_rank_fusion(semantic, keyword, beta, c))
                rows += [
                    {"side": side, "case": i, "beta": beta, "c": c, "K": k, **score(kind, found, correct, k)}
                    for k in KS[kind]
                ]
    return pd.DataFrame(rows)


def report(kind, matrix=False):
    for side, part in score_grid(kind).groupby("side", sort=False):
        print(f"\n{kind.upper()}, {side}: {part['case'].nunique()} golden cases")
        if matrix:
            wide = part.pivot_table(index=["beta", "c"], columns="K", values=METRICS)[METRICS]
            print(wide.to_string(float_format="{:.2f}".format))
        else:  # the best recall for each K, and the best MAP when recall is equal
            mean = part.groupby(["K", "beta", "c"])[METRICS].mean().round(3).reset_index()
            best = mean.sort_values(["recall", "MAP"], ascending=False).groupby("K").head(1).sort_values("K")
            print(best.to_string(index=False))


def show_question(question):
    filters = extract_filters(question)
    print(f"QUESTION: {question}\n\nMETADATA\n{filters.model_dump_json(indent=2)}")
    for title, kind, step, groups in [
        ("CUISINE, included", "cuisine", "cuisine_included", [filters.cuisine_type]),
        ("CUISINE, excluded", "cuisine", "cuisine_excluded", [[c] for c in filters.excluded_cuisines]),
        ("INGREDIENT, included", "ingredient", "ingredients_included", filters.key_ingredients),
        ("INGREDIENT, excluded", "ingredient", "ingredients_excluded", filters.excluded_ingredients),
    ]:
        for words in filter(None, groups):
            print(f"\n{title}: {', '.join(words)}")
            for rank, name in enumerate(hybrid_search(words, names_index(kind), CONFIG[step]), start=1):
                print(f"  {rank}. {name} ({len(recipes(kind, [name]))} recipes)")


if __name__ == "__main__":
    args = sys.argv[1:]
    matrix = "matrix" in args
    kinds = [a for a in args if a in KS]
    if args and not matrix and not kinds:
        show_question(" ".join(args))
    else:
        for kind in kinds or KS:
            report(kind, matrix)
        print("\nbeta: 0 = only BM25, 1 = only embedding. c = the RRF constant")
