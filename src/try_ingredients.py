# question -> metadata LLM -> ingredient words -> closest ingredient names in our data (OpenAI embedding + BM25 + RRF)
# run: .venv/bin/python src/try_ingredients.py                      (best beta and c, the RRF constant, for each K)
#      .venv/bin/python src/try_ingredients.py matrix               (the metrics for every beta, c and K)
#      .venv/bin/python src/try_ingredients.py "your own question"  (one question, step by step)
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi

from generate import extract_alias_filters
from ingest import embedder
from metrics import cuisine_average_precision_at_k, precision_at_k, reciprocal_rank_at_k
from retrieve import reciprocal_rank_fusion, tokenize
from storage import ROOT

K = 10
KS = [1, 3, 5, 10, 20, 50]
BETAS = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1]  # 0 = only BM25, 1 = only embedding
CS = [1, 5, 10, 20, 40, 60, 100]  # the constant in reciprocal rank fusion
METRICS = ["precision", "recall", "MRR", "MAP"]

os.chdir(ROOT)  # the data paths start at the project folder


def embed(texts):
    batches = [texts[i : i + 1000] for i in range(0, len(texts), 1000)]
    return np.array([v for batch in batches for v in embedder(batch, "text-embedding-3-small")])


with open("data/ingredient_names.json", encoding="utf-8") as f:
    RECIPES = {row["name"]: set(row["recipes"]) for row in json.load(f)}  # name -> the recipes that use it
NAMES = list(RECIPES)
name_vectors = embed(NAMES)
bm25 = BM25Okapi([tokenize(name) for name in NAMES])


def rank_names(words):
    # each word is compared on its own, a name keeps its best score
    scores = (name_vectors @ embed(words).T).max(axis=1)
    semantic = [NAMES[i] for i in np.argsort(-scores)]
    keyword_scores = np.max([bm25.get_scores(tokenize(w)) for w in words], axis=0)
    keyword = [NAMES[i] for i in np.argsort(-keyword_scores, kind="stable") if keyword_scores[i] > 0]
    return semantic, keyword, np.sort(scores)[::-1]


def fuse(semantic, keyword, beta, c):
    # a side with weight 0 is left out, or its names would still fill the empty places
    sides = [(side, w) for side, w in [(semantic, beta), (keyword, 1 - beta)] if w > 0]
    lists = [[{"URL": name} for name in side] for side, _ in sides]
    return [r["URL"] for r in reciprocal_rank_fusion(lists, [w for _, w in sides], c)]


def names_with(words):
    # every name that contains one of the words, "chicken" -> "chicken breast", "boneless chicken"
    pattern = "|".join(rf"\b{re.escape(w.lower())}(e?s)?\b" for w in words)
    return [name for name in NAMES if re.search(pattern, name)]


def recipes_with(names):
    return set().union(*(RECIPES[name] for name in names)) if names else set()


def golden_cases():
    # (kind, id, LLM words, correct names): one case per ingredient in the golden questions
    with open("data/golden_filters.json", encoding="utf-8") as f:
        golden = [q for q in json.load(f) if q["expected"]["key_ingredients"] or q["expected"]["excluded_ingredients"]]
    with ThreadPoolExecutor(10) as pool:
        filters = list(pool.map(extract_alias_filters, [q["question"] for q in golden]))
    cases = []
    for q, f in zip(golden, filters):
        for kind, field in [("included", "key_ingredients"), ("excluded", "excluded_ingredients")]:
            for expected in q["expected"][field]:
                correct = names_with(expected)
                # the LLM group for this ingredient is the one that shares a word with it
                words = next((g for g in getattr(f, field) if {w.lower() for w in g} & set(expected)), [])
                if correct:
                    cases.append((kind, q["id"], words, correct))
    return cases


def score(found, correct, k):
    right = recipes_with(correct)
    return {
        "precision": precision_at_k(found[:k], correct, k),
        "recall": len(recipes_with(found[:k]) & right) / len(right),  # share of the right RECIPES that is reached
        "MRR": reciprocal_rank_at_k(found[:k], correct),
        "MAP": cuisine_average_precision_at_k(found, correct, k, len(correct)),
    }


def score_grid():
    # every golden case x beta x c x K
    rows = []
    for i, (kind, _, words, correct) in enumerate(golden_cases()):
        semantic, keyword, _ = rank_names(words) if words else ([], [], [])
        for beta in BETAS:
            for c in CS:
                found = fuse(semantic, keyword, beta, c)
                rows += [{"kind": kind, "case": i, "beta": beta, "c": c, "K": k, **score(found, correct, k)} for k in KS]
    return pd.DataFrame(rows)


def matrix(table):
    for kind, part in table.groupby("kind", sort=False):
        print(f"\n{kind.upper()} INGREDIENTS, mean of {part['case'].nunique()} golden cases")
        wide = part.pivot_table(index=["beta", "c"], columns="K", values=METRICS)[METRICS]
        print(wide.to_string(float_format="{:.2f}".format))


def optimize(table):
    # for each K: the beta and c with the best recall, and the best MAP when recall is equal
    for kind, part in table.groupby("kind", sort=False):
        mean = part.groupby(["K", "beta", "c"])[METRICS].mean().round(3).reset_index()
        best = mean.sort_values(["recall", "MAP"], ascending=False).groupby("K").head(1).sort_values("K")
        print(f"\n{kind.upper()} INGREDIENTS, {part['case'].nunique()} golden cases: best beta and c for each K")
        print(best.to_string(index=False))
        print(f"\nrecall at K = {K}, for every beta (down) and c (across)")
        print(mean[mean["K"] == K].pivot(index="beta", columns="c", values="recall").to_string())


def run(question):
    metadata = extract_alias_filters(question).model_dump()
    print(f"QUESTION: {question}\n\nMETADATA\n{json.dumps(metadata, indent=2, ensure_ascii=False)}")
    for kind, field in [("INCLUDED", "key_ingredients"), ("EXCLUDED", "excluded_ingredients")]:
        for words in metadata[field]:
            semantic, _, scores = rank_names(words)
            top = [{"name": n, "score": round(float(s), 3), "recipes": len(RECIPES[n])} for n, s in zip(semantic[:K], scores)]
            print(f"\n{kind}: {', '.join(words)}\n{pd.DataFrame(top).to_string(index=False)}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] != "matrix":
        run(" ".join(sys.argv[1:]))
    else:
        grid = score_grid()
        matrix(grid) if len(sys.argv) > 1 else optimize(grid)
        print("\nbeta: 0 = only BM25, 1 = only embedding. c = the RRF constant. recall = share of the right recipes reached")
