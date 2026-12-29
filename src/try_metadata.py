# question -> metadata LLM -> cuisine words -> closest cuisine labels (OpenAI embedding + BM25 + RRF)
# run: .venv/bin/python src/try_metadata.py                      (metric matrix: included and excluded cuisines)
#      .venv/bin/python src/try_metadata.py "your own question"  (one question, step by step)
import json
import os
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi

from generate import extract_alias_filters
from ingest import cuisine_text, embedder
from metrics import average_precision_at_k, precision_at_k, recall_at_k, reciprocal_rank_at_k
from retrieve import reciprocal_rank_fusion, tokenize
from storage import ROOT, fetch

K = 6  # chosen: the smallest K with recall 1.0 for included cuisines
KS = range(1, 11)
BETAS = [1]  # chosen: 1 = only embedding, 0 = only BM25
CS = [10]  # chosen: the constant in reciprocal rank fusion

os.chdir(ROOT)  # the data paths start at the project folder


def embed(texts):
    return np.array(embedder(texts, "text-embedding-3-small"))


with open(fetch("data/recipes.json"), encoding="utf-8") as f:
    count = Counter(cuisine_text(r["Cuisine"]) for r in json.load(f) if r["Cuisine"])
df = pd.DataFrame(count.items(), columns=["cuisine", "recipes"])
label_vectors = embed(df["cuisine"].tolist())


def rank_labels(words):
    # each cuisine word is compared on its own, a label keeps its best score
    scores = label_vectors @ embed(words).T
    ranked = df.assign(score=scores.max(axis=1).round(3), word=[words[i] for i in scores.argmax(axis=1)])
    ranked = ranked.sort_values("score", ascending=False)
    ranked.insert(0, "rank", range(1, len(ranked) + 1))
    return ranked


def run(question):
    metadata = extract_alias_filters(question).model_dump()
    print(f"QUESTION: {question}\n\nMETADATA\n{json.dumps(metadata, indent=2, ensure_ascii=False)}")
    for kind, field in [("INCLUDED", "cuisine_type"), ("EXCLUDED", "excluded_cuisines")]:
        if metadata[field]:
            print(f"\n{kind}: {', '.join(metadata[field])}\n{rank_labels(metadata[field]).head(K).to_string(index=False)}")


def golden_cases():
    # (kind, cuisine words, correct labels): the golden questions after the LLM, plus the golden cuisine words
    with open("data/golden_cuisine_questions.json", encoding="utf-8") as f:
        questions = json.load(f)
    with ThreadPoolExecutor(10) as pool:
        filters = list(pool.map(extract_alias_filters, [q["question"] for q in questions]))
    cases = []
    for q, f in zip(questions, filters):
        cases += [("included", f.cuisine_type, q["cuisines"]), ("excluded", f.excluded_cuisines, q["excluded_cuisines"])]
    with open("data/golden_cuisines.json", encoding="utf-8") as f:
        cases += [("included", [w["word"]], w["labels"]) for w in json.load(f)]
    return [(kind, words, [cuisine_text(c) for c in labels]) for kind, words, labels in cases if labels]


def matrix():
    labels = df["cuisine"].tolist()
    bm25 = BM25Okapi([tokenize(c) for c in labels])
    ranked = []
    for kind, words, correct in golden_cases():
        if not words:  # the LLM missed it, so nothing is found
            ranked.append((kind, [], [], correct))
            continue
        semantic = rank_labels(words)["cuisine"].tolist()
        scores = np.max([bm25.get_scores(tokenize(w)) for w in words], axis=0)
        keyword = [labels[i] for i in np.argsort(-scores) if scores[i] > 0]
        ranked.append((kind, [{"URL": c} for c in semantic], [{"URL": c} for c in keyword], correct))

    rows = []
    for beta in BETAS:
        for c in CS:
            for kind, semantic, keyword, correct in ranked:
                # a side with weight 0 is left out, or its labels would still fill the empty places
                sides = [(side, w) for side, w in [(semantic, beta), (keyword, 1 - beta)] if w > 0]
                fused = reciprocal_rank_fusion([s for s, _ in sides], [w for _, w in sides], c)
                names = [r["URL"] for r in fused]
                for k in KS:
                    rows.append({
                        "kind": kind,
                        "beta": beta,
                        "c": c,
                        "K": k,
                        "precision": precision_at_k(names[:k], correct, k),
                        "recall": recall_at_k(names[:k], correct),
                        "MRR": reciprocal_rank_at_k(names[:k], correct),
                        "MAP": average_precision_at_k(names[:k], correct),
                    })
    table = pd.DataFrame(rows)
    metrics = ["precision", "recall", "MRR", "MAP"]
    for kind in ["included", "excluded"]:
        cases = sum(r[0] == kind for r in ranked)
        part = table[table["kind"] == kind].groupby(["beta", "c", "K"])[metrics].mean()
        print(f"\n{kind.upper()} CUISINES, mean of {cases} golden cases")
        print(part.to_string(float_format="{:.3f}".format))
    print("\nbeta: 0 = only BM25, 1 = only embedding. c = the RRF constant")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        run(" ".join(sys.argv[1:]))
    else:
        matrix()
