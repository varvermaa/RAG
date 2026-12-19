import pandas as pd 
import numpy as np 
import random
from datetime import datetime
import json
import string 
import secrets
from datetime import timezone
from pathlib import Path

from schema import EvalLog

from retrieve import select_static_retriever,select_bm_retriever,load_embedded,select_embedding_retriever


current_time = datetime.now()

def read_golden_dataset(path: str = "data/golden_set.json"):

    path = Path(path)
    with open(path,"r",encoding="utf-8") as f:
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
    seen = set()          # correct recipes already counted, so repeats don't count twice
    hits = 0              # correct recipes found so far
    total = 0.0           # running sum of precision at each correct rank
    for rank, name in enumerate(retrieved, start=1):
        if name in exp and name not in seen:
            seen.add(name)
            hits += 1
            total += hits / rank     # precision at this rank
    return total / len(exp)


def reciprocal_rank_at_k(retrieved, expected):
    if not expected:
        return None
    exp = set(expected)
    for rank, name in enumerate(retrieved, start=1):
        if name in exp:
            return 1 / rank      # rank of the first correct recipe
    return 0.0                   # no correct recipe in the top k


def hit_at_k(retrieved, expected):
    if not expected:
        return None
    return 1 if set(expected) & set(retrieved) else 0   # any expected recipe in the top k


def simulation(data, k, version,path):
    gd = read_golden_dataset(path)
    logs = []
    run_id = secrets.token_urlsafe(8)   # one id for the whole run

    for i in gd:
        results = select_embedding_retriever(i['question'], data, k)
        names = [r['TranslatedRecipeName'] for r in results]
        cuisines = [r['Cuisine'] for r in results]
        scores = [r['score'] for r in results]
        top_score = scores[0] if scores else None

        print(i['id'], i['question'])

        # recipe metrics stay None when the question expects no recipe
        recall = precision = average_precision = reciprocal_rank = hit = None
        if i['expected_recipes']:
            recall = recall_at_k(names, i['expected_recipes'])
            precision = precision_at_k(names, i['expected_recipes'])
            average_precision = average_precision_at_k(names, i['expected_recipes'])
            reciprocal_rank = reciprocal_rank_at_k(names, i['expected_recipes'])
            hit = hit_at_k(names, i['expected_recipes'])
            # print(f"expected:  {i['expected_recipes']}")
            # print(f"retrieved: {names}")
            # print(f"recall@{k}: {recall:.2f}  precision@{k}: {precision:.2f}")

        # cuisine metrics stay None when the question expects no cuisine
        cuisine_precision = cuisine_hit = cuisine_average_precision = cuisine_reciprocal_rank = None
        if i['expected_cuisine']:
            cuisine_precision = precision_at_k(cuisines, i['expected_cuisine'])
            cuisine_hit = hit_at_k(cuisines, i['expected_cuisine'])
            # same rule as recipe AP: each expected cuisine counted once, divided by number expected
            cuisine_average_precision = average_precision_at_k(cuisines, i['expected_cuisine'])
            cuisine_reciprocal_rank = reciprocal_rank_at_k(cuisines, i['expected_cuisine'])

        # one log entry per question
        logs.append(EvalLog(timestamp = current_time.isoformat(),
                            run_id = run_id,
                            id=i['id'], question=i['question'],
                            correct_answer=i['expected_recipes'],
                            output_answer=names, recall=recall,
                            precision=precision,
                            average_precision=average_precision,
                            reciprocal_rank=reciprocal_rank,
                            hit=hit,
                            expected_cuisine=i['expected_cuisine'] or [],
                            retrieved_cuisines=cuisines,
                            cuisine_precision=cuisine_precision,
                            cuisine_hit=cuisine_hit,
                            cuisine_average_precision=cuisine_average_precision,
                            cuisine_reciprocal_rank=cuisine_reciprocal_rank,
                            retrieved_scores=scores,
                            top_score=top_score,
                            k=k, type=i['type'], version=version))
       
    # JSONL: one JSON object per line, appended, so earlier runs are never touched
    with open("log.jsonl", "a", encoding="utf-8") as f:
        for log in logs:
            f.write(log.model_dump_json() + "\n")
    return logs


