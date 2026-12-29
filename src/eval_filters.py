import json

import pandas as pd
from pydantic import ValidationError
from tqdm import tqdm

from generate import extract_alias_filters
from storage import fetch

HARD = ["preparation_time_minutes", "preparation_time_criteria"]  # used directly
MATCHED = ["key_ingredients", "excluded_ingredients", "cuisine_type", "excluded_cuisines"]  # matched to the data's names first


def clean(word):
    word = word.lower().strip()
    if word.endswith("oes"):
        return word[:-2]
    return word[:-1] if word.endswith("s") and not word.endswith("ss") else word


def as_groups(field, value):
    # every field becomes a list of groups, so all fields are scored the same way
    if value is None or value == []:
        return []
    if field in HARD:
        return [{str(value)}]
    if field in ("cuisine_type", "excluded_cuisines"):
        return [{clean(w) for w in value}]
    return [{clean(w) for w in group} for group in value]


def score_field(field, expected, predicted):
    # tp = right value, fp = value that should not be there, fn = value that was missed
    optional = {clean(w) for w in expected["optional"]}
    missing = as_groups(field, expected.get(field))
    tp = fp = 0
    for group in as_groups(field, predicted[field]):
        match = next((m for m in missing if m & group), None)
        if match:
            missing.remove(match)
            tp += 1
        elif not group & optional:
            fp += 1
    return tp, fp, len(missing)


def run_filters(path="data/golden_filters.json"):
    with open(fetch(path), "r", encoding="utf-8") as f:
        golden = json.load(f)
    rows = []
    for q in tqdm(golden, desc="filters"):
        try:
            predicted = extract_alias_filters(q["question"])
        except ValidationError:
            predicted = None
        valid = predicted is not None
        predicted = predicted.model_dump() if valid else {f: None for f in HARD + MATCHED}
        for field in HARD + MATCHED:
            tp, fp, fn = score_field(field, q["expected"], predicted)
            rows.append(
                {
                    "id": q["id"],
                    "question": q["question"],
                    "field": field,
                    "kind": "hard" if field in HARD else "matched",
                    "valid": valid,
                    "tp": tp,
                    "fp": fp,
                    "fn": fn,
                    "correct": valid and fp == 0 and fn == 0,
                    "expected": q["expected"].get(field),
                    "predicted": predicted[field],
                }
            )
    return pd.DataFrame(rows)


def summary(df, by):
    t = df.groupby(by, sort=False).agg(tp=("tp", "sum"), fp=("fp", "sum"), fn=("fn", "sum"), accuracy=("correct", "mean"))
    t["precision"] = t.tp / (t.tp + t.fp)
    t["recall"] = t.tp / (t.tp + t.fn)
    t["f1"] = 2 * t.tp / (2 * t.tp + t.fp + t.fn)
    return t.round(3)


if __name__ == "__main__":
    df = run_filters()
    per_question = df.groupby("id").agg(valid=("valid", "all"), correct=("correct", "all"))
    print(f"\nquestions: {len(per_question)}")
    print(f"valid structure:            {per_question.valid.mean():.1%}")
    print(f"exact match (all 6 fields): {per_question.correct.mean():.1%}")
    print(f"\n{summary(df, 'kind')}\n\n{summary(df, 'field')}\n\nwrong fields:")
    for r in df[~df.correct].itertuples():
        print(f"  {r.id} {r.question!r}\n      {r.field}: expected {r.expected} | got {r.predicted}")
