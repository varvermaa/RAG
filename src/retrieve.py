import json
from pathlib import Path

import numpy as np
import re
from rank_bm25 import BM25Okapi
from generate import extract_alias_filters, extract_filters

from ingest import extract_data, create_chunks, format_text, embedder, load_ingredient_names, load_vocab

from storage import fetch

# beta, RRF constant and K of every retrieval step, change them there
with open(Path(__file__).with_name("retrieval_config.json"), encoding="utf-8") as f:
    CONFIG = json.load(f)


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
        value = f"{c.TranslatedRecipeName}, {c.TranslatedIngredients}, {c.Cuisine}, {c.TranslatedInstructions}"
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
                f"'score =' {i}, {chunks[i].TranslatedRecipeName}, {chunks[i].TranslatedIngredients}, {chunks[i].Cuisine}, {chunks[i].TranslatedInstructions}"
                for i in top
            ]
        )
        return top_val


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
    return re.search(pattern, recipe["TranslatedIngredients"].lower()) is not None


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
        data = [r for r in data if item.lower() not in r["TranslatedIngredients"].lower()]

    if filters.cuisine_type is not None:
        data = [r for r in data if filters.cuisine_type.lower() in r["Cuisine"].lower()]

    return data


def has_metadata(filters):
    return bool(
        filters.preparation_time_minutes is not None
        or filters.key_ingredients
        or filters.excluded_ingredients
        or filters.cuisine_type
        or getattr(filters, "excluded_cuisines", None)  # the older QueryFilter does not have it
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
                    f"{r['TranslatedRecipeName']} {r['TranslatedIngredients']} {r['Cuisine']} {r['TranslatedInstructions']}"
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


def select_hybrid_retriever(question, data, k, beta=0.7, c=10, pool=50, search_original=False):
    # single hop: every filter the user states is hard, null fields are skipped inside apply_filters
    filters = extract_filters(question)

    allowed = apply_filters(data, filters)
    if not allowed:
        return []

    # v8: search_original=True searches the user's question, not the LLM's rewritten query
    search_text = filters.query if has_metadata(filters) and not search_original else question
    semantic = select_embedding_retriever(search_text, allowed, pool)
    keyword = select_keyword_retriever(search_text, data, allowed, pool)

    results = reciprocal_rank_fusion([semantic, keyword], [beta, 1 - beta], c)[:k]
    return [{**r, "filter_used": has_metadata(filters)} for r in results]


VOCAB = {}


def match_vocab(group, kind, k_words, per_word=True):
    # top k_words names in the data, of this kind, for EACH word in the group, or for the whole group together
    if not VOCAB:
        VOCAB["names"], vectors = load_vocab()
        VOCAB["vectors"] = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    rows = [i for i, v in enumerate(VOCAB["names"]) if v["kind"] == kind]
    words = np.array(embedder(group, "text-embedding-3-small"))
    words = words / np.linalg.norm(words, axis=1, keepdims=True)
    scores = VOCAB["vectors"][rows] @ words.T  # one column per word
    if not per_word:
        scores = scores.max(axis=1, keepdims=True)  # a name keeps its best score
    names = set()
    for column in scores.T:
        names |= {VOCAB["names"][rows[i]]["name"] for i in np.argsort(column)[::-1][:k_words]}
    return names


INGREDIENTS = {}


def recipes_near(group, k, beta, c):
    # hybrid search over the ingredient names, returns the URLs of the recipes that use one of the k closest names
    if not INGREDIENTS:
        names, vectors, urls = load_ingredient_names()
        INGREDIENTS.update(names=names, vectors=vectors, urls=dict(zip(names, urls)))
        INGREDIENTS["bm25"] = BM25Okapi([tokenize(name) for name in names])
    names = INGREDIENTS["names"]
    # a name keeps its best score over all words in the group
    scores = (INGREDIENTS["vectors"] @ np.array(embedder(group, "text-embedding-3-small")).T).max(axis=1)
    semantic = [{"URL": names[i]} for i in np.argsort(-scores)]
    scores = np.max([INGREDIENTS["bm25"].get_scores(tokenize(word)) for word in group], axis=0)
    keyword = [{"URL": names[i]} for i in np.argsort(-scores, kind="stable") if scores[i] > 0]
    closest = reciprocal_rank_fusion([semantic, keyword], [beta, 1 - beta], c)[:k]
    return set().union(*(INGREDIENTS["urls"][r["URL"]] for r in closest))


def apply_alias_filters(data, filters, config=CONFIG):
    minutes = filters.preparation_time_minutes
    if minutes is not None:
        data = [r for r in data if r["TotalTimeInMins"] > 0]  # 0 means the time is unknown
        if filters.preparation_time_criteria == "more than":
            data = [r for r in data if r["TotalTimeInMins"] >= minutes]
        elif filters.preparation_time_criteria == "exactly":
            data = [r for r in data if r["TotalTimeInMins"] == minutes]
        else:
            data = [r for r in data if r["TotalTimeInMins"] <= minutes]

    # a group is the main ingredient name + its synonyms: any of them in the ingredient list counts,
    # and so does any of the closest ingredient names in our data
    step = config["ingredients_included"]
    for group in filters.key_ingredients:
        near = recipes_near(group, step["k"], step["beta"], step["rrf_c"])
        data = [r for r in data if r["URL"] in near or any(has_ingredient(r, name) for name in group)]

    step = config["ingredients_excluded"]
    for group in filters.excluded_ingredients:
        near = recipes_near(group, step["k"], step["beta"], step["rrf_c"])
        data = [r for r in data if r["URL"] not in near and not any(has_ingredient(r, name) for name in group)]

    if filters.cuisine_type:
        labels = match_vocab(filters.cuisine_type, "cuisine", config["cuisine_included"]["k"], per_word=False)
        data = [r for r in data if r["Cuisine"] in labels]

    if filters.excluded_cuisines:
        labels = match_vocab(filters.excluded_cuisines, "cuisine", config["cuisine_excluded"]["k"])
        data = [r for r in data if r["Cuisine"] not in labels]

    return data


def select_vocab_retriever(question, data, k=None, beta=None, c=None, pool=None, config=CONFIG):
    # v11: time, ingredients and cuisine are hard filters, then hybrid search. settings come from retrieval_config.json
    step = config["recipe_search"]
    k = step["k"] if k is None else k
    beta = step["beta"] if beta is None else beta
    c = step["rrf_c"] if c is None else c
    pool = step["pool"] if pool is None else pool
    filters = extract_alias_filters(question)
    allowed = apply_alias_filters(data, filters, config)
    if not allowed:
        return []
    search_text = filters.query if has_metadata(filters) else question
    semantic = select_embedding_retriever(search_text, allowed, pool)
    keyword = select_keyword_retriever(search_text, data, allowed, pool)
    results = reciprocal_rank_fusion([semantic, keyword], [beta, 1 - beta], c)[:k]
    return [{**r, "filter_used": has_metadata(filters)} for r in results]
