from datetime import datetime
import json
import secrets
from pathlib import Path

from tqdm import tqdm

from schema import EvalLog
from storage import fetch, push

from app import extract_filters
from retrieve import select_embedding_retriever, select_filtered_retriever, select_hybrid_retriever


current_time = datetime.now()


def read_golden_dataset(path: str = "data/golden_set.json"):
    path = Path(fetch(path))
    with open(path, "r", encoding="utf-8") as f:
        gd = json.load(f)
        return gd


def recall_at_k(retrieved, expected):
    if not expected:
        return None
    exp = set(expected)
    return len(exp & set(retrieved)) / len(exp)


def precision_at_k(retrieved, expected):
    if not expected or not retrieved:
        return None
    exp = set(expected)
    return sum(1 for r in retrieved if r in exp) / len(retrieved)


def average_precision_at_k(retrieved, expected):
    if not expected:
        return None
    exp = set(expected)
    seen = set()
    hits = 0
    total = 0.0
    for rank, name in enumerate(retrieved, start=1):
        if name in exp and name not in seen:
            seen.add(name)
            hits += 1
            total += hits / rank
    return total / len(exp)


def reciprocal_rank_at_k(retrieved, expected):
    if not expected:
        return None
    exp = set(expected)
    for rank, name in enumerate(retrieved, start=1):
        if name in exp:
            return 1 / rank
    return 0.0


def hit_at_k(retrieved, expected):
    if not expected:
        return None
    return 1 if set(expected) & set(retrieved) else 0


def time_precision(results, max_minutes):
    if not results:
        return None
    return sum(r["TotalTimeInMins"] <= max_minutes for r in results) / len(results)


def simulation(data, k, version, path, retriever=select_embedding_retriever, **params):
    gd = read_golden_dataset(path)
    logs = []
    run_id = secrets.token_urlsafe(8)

    for i in tqdm(gd, desc=f"{version} k={k}"):
        results = retriever(i["question"], data, k, **params)
        filter_used = results[0].get("filter_used", False) if results else True
        filters = None
        if retriever in (select_filtered_retriever, select_hybrid_retriever):
            filters = extract_filters(i["question"]).model_dump()
        names = [r["TranslatedRecipeName"] for r in results]
        cuisines = [r["Cuisine"] for r in results]
        scores = [r["score"] for r in results]
        top_score = scores[0] if scores else None

        recall = precision = average_precision = reciprocal_rank = hit = None
        if i["expected_recipes"]:
            recall = recall_at_k(names, i["expected_recipes"])
            precision = precision_at_k(names, i["expected_recipes"])
            average_precision = average_precision_at_k(names, i["expected_recipes"])
            reciprocal_rank = reciprocal_rank_at_k(names, i["expected_recipes"])
            hit = hit_at_k(names, i["expected_recipes"])

        cuisine_precision = cuisine_hit = cuisine_average_precision = cuisine_reciprocal_rank = None
        if i["expected_cuisine"]:
            cuisine_precision = precision_at_k(cuisines, i["expected_cuisine"])
            cuisine_hit = hit_at_k(cuisines, i["expected_cuisine"])
            cuisine_average_precision = average_precision_at_k(cuisines, i["expected_cuisine"])
            cuisine_reciprocal_rank = reciprocal_rank_at_k(cuisines, i["expected_cuisine"])

        logs.append(
            EvalLog(
                timestamp=current_time.isoformat(),
                run_id=run_id,
                id=i["id"],
                question=i["question"],
                correct_answer=i["expected_recipes"],
                output_answer=names,
                recall=recall,
                precision=precision,
                average_precision=average_precision,
                reciprocal_rank=reciprocal_rank,
                hit=hit,
                expected_cuisine=i["expected_cuisine"] or [],
                retrieved_cuisines=cuisines,
                cuisine_precision=cuisine_precision,
                cuisine_hit=cuisine_hit,
                cuisine_average_precision=cuisine_average_precision,
                cuisine_reciprocal_rank=cuisine_reciprocal_rank,
                retrieved_scores=scores,
                top_score=top_score,
                filter_used=filter_used,
                filters=filters,
                params=params or None,
                k=k,
                type=i["type"],
                version=version,
            )
        )

    # fetch first: appending to a missing local log would overwrite the S3 history on push
    with open(fetch("log.jsonl"), "a", encoding="utf-8") as f:
        for log in logs:
            f.write(log.model_dump_json() + "\n")
    push("log.jsonl")
    return logs
