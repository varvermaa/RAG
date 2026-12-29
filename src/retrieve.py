import numpy as np
import re
from rank_bm25 import BM25Okapi
from app import extract_filters
from schema import QueryFilter

from ingest import extract_data, create_chunks, format_text, embedder, VECTORS, RECIPES

import json

from storage import fetch


def select_static_retriever():
    df = extract_data(fetch("data/indian_recipes.csv"))
    chunks, failed = create_chunks(df)
    clean_text = "\n".join([format_text(i) for i in chunks[:3]])

    return clean_text


def select_bm_retriever(input):
    df = extract_data(fetch("data/indian_recipes.csv"))
    chunks, failed = create_chunks(df)
    tokenized_corpus = []
    for c in chunks:
        value = f"{c.TranslatedRecipeName}, {c.Cleaned_Ingredients}, {c.Cuisine}, {c.TranslatedInstructions}"
        lower_value = value.lower()
        lower_value_reg = re.findall(r"[a-z]+", lower_value)
        tokenized_corpus.append(lower_value_reg)

    context = BM25Okapi(tokenized_corpus)

    scores = context.get_scores(re.findall(r"[a-z]+", input.lower()))

    top = np.argsort(scores)[::-1][:10]

    if scores.max() == 0:
        return ""
    else:
        top_val = "\n".join(
            [
                f"'score =' {i}, {chunks[i].TranslatedRecipeName}, {chunks[i].Cleaned_Ingredients}, {chunks[i].Cuisine}, {chunks[i].TranslatedInstructions}"
                for i in top
            ]
        )
        return top_val


def load_embedded(vectors=VECTORS, recipes=RECIPES):
    """Recipes as dicts, each with its "embedding" list, same shape as the old embedded_recipes.json."""
    vecs = np.load(fetch(vectors)).astype(np.float64).tolist()
    with open(fetch(recipes), "r") as f:
        data = json.load(f)
    assert len(data) == len(vecs), f"{len(data)} recipes but {len(vecs)} vectors"
    for d, v in zip(data, vecs):
        d["embedding"] = v
    return data


def select_embedding_retriever(input, data, k):
    q = np.array(embedder(input, "text-embedding-3-small")[0])

    c = np.array([d["embedding"] for d in data])

    scores = (c @ q) / (np.linalg.norm(c, axis=1) * np.linalg.norm(q))

    scores_sort = np.argsort(scores)[::-1][:k]

    buffer = []
    for i in scores_sort:
        buffer.append({**data[i], "score": float(scores[i])})
    return buffer


def has_ingredient(recipe, item):
    pattern = rf"\b{re.escape(item.lower())}(e?s)?\b"
    return re.search(pattern, recipe["Cleaned_Ingredients"].lower()) is not None


def apply_filters(data, filters):
    minutes = filters.preparation_time_minutes
    if minutes is not None:
        if filters.preparation_time_criteria == "more than":
            data = [r for r in data if r["TotalTimeInMins"] >= minutes]
        elif filters.preparation_time_criteria == "exactly":
            data = [r for r in data if r["TotalTimeInMins"] == minutes]
        else:
            data = [r for r in data if r["TotalTimeInMins"] <= minutes]

    for item in filters.key_ingredients:
        data = [r for r in data if has_ingredient(r, item)]

    for item in filters.excluded_ingredients:
        data = [r for r in data if item.lower() not in r["Cleaned_Ingredients"].lower()]

    if filters.cuisine_type is not None:
        data = [r for r in data if filters.cuisine_type.lower() in r["Cuisine"].lower()]

    return data


def has_metadata(filters):
    return bool(
        filters.preparation_time_minutes is not None
        or filters.key_ingredients
        or filters.excluded_ingredients
        or filters.cuisine_type
    )


def select_filtered_retriever(question, data, k):
    filters = extract_filters(question)

    if has_metadata(filters):
        allowed = apply_filters(data, filters)
        results = select_embedding_retriever(filters.query, allowed, k) if allowed else []
        filter_used = True
    else:
        results = select_embedding_retriever(question, data, k)
        filter_used = False

    return [{**r, "filter_used": filter_used} for r in results]


BM25_INDEX = {}


def tokenize(text):
    return re.findall(r"[a-z]+", text.lower())


def bm25_index(data):
    if id(data) not in BM25_INDEX:
        BM25_INDEX[id(data)] = BM25Okapi(
            [
                tokenize(
                    f"{r['TranslatedRecipeName']} {r['Cleaned_Ingredients']} {r['Cuisine']} {r['TranslatedInstructions']}"
                )
                for r in data
            ]
        )
    return BM25_INDEX[id(data)]


def select_keyword_retriever(question, data, allowed, k):
    scores = bm25_index(data).get_scores(tokenize(question))
    allowed_urls = {r["URL"] for r in allowed}
    ranked = [i for i in np.argsort(scores)[::-1] if scores[i] > 0 and data[i]["URL"] in allowed_urls]
    return [{**data[i], "score": float(scores[i])} for i in ranked[:k]]


def reciprocal_rank_fusion(lists, weights, c=10):
    scores, recipes = {}, {}
    for ranked, weight in zip(lists, weights):
        for rank, r in enumerate(ranked, start=1):
            scores[r["URL"]] = scores.get(r["URL"], 0) + weight / (c + rank)
            recipes[r["URL"]] = r
    order = sorted(scores, key=scores.get, reverse=True)
    return [{**recipes[url], "score": scores[url]} for url in order]


def select_hybrid_retriever(question, data, k, beta=0.7, c=10, boost_weight=0.25, pool=50):
    filters = extract_filters(question)
    must_follow = filters.model_copy(update={"key_ingredients": [], "cuisine_type": None})
    boost = QueryFilter(
        query=filters.query, key_ingredients=filters.key_ingredients, cuisine_type=filters.cuisine_type
    )

    allowed = apply_filters(data, must_follow)
    if not allowed:
        return []

    search_text = filters.query if has_metadata(must_follow) else question
    semantic = select_embedding_retriever(search_text, allowed, len(allowed))
    keyword = select_keyword_retriever(search_text, data, allowed, pool)
    lists = [semantic[:pool], keyword]
    weights = [beta, 1 - beta]
    if has_metadata(boost):
        lists.append(apply_filters(semantic, boost)[:pool])
        weights.append(boost_weight)

    results = reciprocal_rank_fusion(lists, weights, c)[:k]
    return [{**r, "filter_used": has_metadata(filters)} for r in results]
