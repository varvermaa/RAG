import asyncio
import re

import numpy as np
from rank_bm25 import BM25Okapi

from config import CONFIG
from generate import extract_filters
from ingest import embedder, load_names


# ---------- hybrid search: the same function finds cuisines, ingredients and recipes ----------

INDEXES = {}


def tokenize(text):
    return re.findall(r"[a-z]+", text.lower())


def make_index(ids, vectors, texts):
    vectors = np.array(vectors)
    return {
        "ids": ids,
        "vectors": vectors / np.linalg.norm(vectors, axis=1, keepdims=True),
        "bm25": BM25Okapi([tokenize(text) for text in texts]),
    }


def names_index(kind):
    # kind is "ingredient" or "cuisine", built once
    if kind not in INDEXES:
        names, vectors, urls = load_names(kind)
        INDEXES[kind] = {**make_index(names, vectors, names), "urls": dict(zip(names, urls))}  # name -> its recipes
    return INDEXES[kind]


def recipe_index(data):
    # built once for each dataset
    if id(data) not in INDEXES:
        INDEXES[id(data)] = make_index(
            [r["URL"] for r in data],
            [r["embedding"] for r in data],
            [
                f"{r['TranslatedRecipeName']} {r['TranslatedIngredients']} {r['Cuisine']} {r['TranslatedInstructions']}"
                for r in data
            ],
        )
    return INDEXES[id(data)]


def rank_both(texts, index, allowed=None, pool=None):
    # two ranked lists of ids: by embedding and by BM25. each text is searched on its own, an id keeps its best score
    texts_vectors = np.array(embedder(texts))
    texts_vectors = texts_vectors / np.linalg.norm(texts_vectors, axis=1, keepdims=True)
    meaning = (index["vectors"] @ texts_vectors.T).max(axis=1)
    keywords = np.max([index["bm25"].get_scores(tokenize(text)) for text in texts], axis=0)

    def best(scores, lowest):
        order = np.argsort(-scores, kind="stable")
        ids = [index["ids"][i] for i in order if scores[i] > lowest]
        return [i for i in ids if allowed is None or i in allowed][:pool]

    return best(meaning, -np.inf), best(keywords, 0)


def reciprocal_rank_fusion(semantic, keyword, beta, c):
    # two ranked lists of ids -> {id: score}, best first. beta = weight of the embedding, 1 - beta = weight of BM25
    scores = {}
    for ranked, weight in [(semantic, beta), (keyword, 1 - beta)]:
        if weight == 0:  # left out, or its ids would still fill the empty places
            continue
        for rank, item in enumerate(ranked, start=1):
            scores[item] = scores.get(item, 0) + weight / ((c or 0) + rank)
    return dict(sorted(scores.items(), key=lambda pair: pair[1], reverse=True))


def hybrid_search(texts, index, step, allowed=None):
    # the k best ids with their scores, step is one block of retrieval_config.json
    semantic, keyword = rank_both(texts, index, allowed, step.get("pool"))
    scores = reciprocal_rank_fusion(semantic, keyword, step["beta"], step["rrf_c"])
    return dict(list(scores.items())[: step["k"]])


# ---------- hard filters ----------


def recipes_near(words, kind, step):
    # URLs of the recipes that use one of the k closest names
    index = names_index(kind)
    return set().union(*(index["urls"][name] for name in hybrid_search(words, index, step)))


def has_ingredient(recipe, item):
    pattern = rf"\b{re.escape(item.lower())}(e?s)?\b"
    return re.search(pattern, recipe["TranslatedIngredients"].lower()) is not None


async def search_together(searches):
    # each search makes one embedding call: send them all at the same time, results come back in the same order
    return await asyncio.gather(*(asyncio.to_thread(recipes_near, *search) for search in searches))


def apply_filters(data, filters, config=CONFIG):
    minutes = filters.preparation_time_minutes
    if minutes is not None:
        data = [r for r in data if r["TotalTimeInMins"] > 0]  # 0 means the time is unknown
        if filters.preparation_time_criteria == "more than":
            data = [r for r in data if r["TotalTimeInMins"] >= minutes]
        elif filters.preparation_time_criteria == "exactly":
            data = [r for r in data if r["TotalTimeInMins"] == minutes]
        else:
            data = [r for r in data if r["TotalTimeInMins"] <= minutes]

    # (words, kind, step, keep the recipes found or remove them)
    steps = [(group, "ingredient", "ingredients_included", True) for group in filters.key_ingredients]
    steps += [(group, "ingredient", "ingredients_excluded", False) for group in filters.excluded_ingredients]
    if filters.cuisine_type:  # k labels for the whole question
        steps += [(filters.cuisine_type, "cuisine", "cuisine_included", True)]
    # k labels for each word, a wrong label would remove good recipes
    steps += [([cuisine], "cuisine", "cuisine_excluded", False) for cuisine in filters.excluded_cuisines]

    for kind in {kind for _, kind, _, _ in steps}:
        names_index(kind)  # build it before the threads start, or each thread would build its own
    found = asyncio.run(search_together([(words, kind, config[step]) for words, kind, step, _ in steps]))

    for (words, kind, _, keep), near in zip(steps, found):
        if kind == "ingredient":  # the exact words count too, not only the closest names
            near = near | {r["URL"] for r in data if any(has_ingredient(r, name) for name in words)}
        data = [r for r in data if (r["URL"] in near) == keep]

    return data


def has_metadata(filters):
    return any(value for field, value in filters.model_dump().items() if field not in ("query", "preparation_time_criteria"))


# ---------- the pipeline ----------


def select_hybrid_retriever(question, data, k=None, config=CONFIG):
    # question -> metadata LLM -> hard filters -> hybrid search -> top k. settings come from retrieval_config.json
    filters = extract_filters(question)
    allowed = {r["URL"]: r for r in apply_filters(data, filters, config)}
    if not allowed:
        return []
    filter_used = has_metadata(filters)
    step = {**config["recipe_search"], "k": k or config["recipe_search"]["k"]}
    found = hybrid_search([filters.query if filter_used else question], recipe_index(data), step, allowed)
    return [{**allowed[url], "score": score, "filter_used": filter_used} for url, score in found.items()]
