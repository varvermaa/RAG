import json
from collections import Counter

import pandas as pd

from config import SETTINGS
from storage import fetch

from metrics import precision_at_k, cuisine_average_precision_at_k


def as_list(v):
    return v if isinstance(v, list) else []


def load_log(dtype=True):
    df = pd.read_json(fetch("log"), lines=True, dtype=dtype)

    # rescore every run with the current metric definitions, so old and new runs compare
    with open(fetch("recipes"), "r") as f:
        cuisine_counts = Counter(r["Cuisine"] for r in json.load(f))
    rows = list(zip(df["output_answer"], df["correct_answer"], df["retrieved_cuisines"], df["expected_cuisine"], df["k"]))
    df["precision"] = pd.Series([precision_at_k(as_list(o), as_list(c), k) for o, c, _, _, k in rows], index=df.index, dtype=float)
    df["cuisine_precision"] = pd.Series(
        [precision_at_k(as_list(rc), as_list(ec), k) for _, _, rc, ec, k in rows], index=df.index, dtype=float
    )
    df["cuisine_average_precision"] = pd.Series(
        [
            cuisine_average_precision_at_k(as_list(rc), as_list(ec), k, sum(cuisine_counts[c] for c in as_list(ec)))
            for _, _, rc, ec, k in rows
        ],
        index=df.index,
        dtype=float,
    )
    return df


METRICS = {
    "recall": "recall",
    "precision": "precision",
    "average_precision": "MAP",
    "reciprocal_rank": "MRR",
    "cuisine_precision": "cuisine_precision",
    "cuisine_reciprocal_rank": "cuisine_MRR",
}


def load_versions(old, new, k):
    df = load_log()
    df = df[(df["k"] == k) & df["version"].isin([old, new])]
    return df.drop_duplicates(["version", "id"], keep="last")


def compare_questions(old, new, ids, k):
    df = load_versions(old, new, k).set_index(["id", "version"])
    print(f"\n=== {old} vs {new}, k={k}: selected questions ===")
    for i in ids:
        print(f"\n{i} {df.loc[(i, new), 'question']}")
        for v in [old, new]:
            r = df.loc[(i, v)]
            scores = " | ".join(f"{m} {r[m]:.2f}" for m in METRICS if pd.notna(r[m]))
            print(f"  {v}: {scores or 'no answer key'}")
            if isinstance(r.get("filters"), dict):
                print(f"     filters: {json.dumps(r['filters'])}")
            for rank, name in enumerate(r["output_answer"], start=1):
                print(f"     {rank}. {name.strip()}")
            if not r["output_answer"]:
                print("     nothing returned")


RECIPE_METRICS = {
    "recall": "recall",
    "precision": "precision",
    "average_precision": "MAP",
    "reciprocal_rank": "MRR",
}
CUISINE_METRICS = {
    "cuisine_precision": "precision",
    "cuisine_reciprocal_rank": "MRR",
}


def version_label(version):
    note = SETTINGS["evaluation"]["version_notes"].get(version.split("_beta")[0])
    return f"{version} | {note}" if note else version


def version_table(df, versions):
    parts = {}
    for section, metrics in [("recipe", RECIPE_METRICS), ("cuisine", CUISINE_METRICS)]:
        scored = df.dropna(subset=list(metrics), how="all")
        if scored.empty:
            continue
        table = scored.groupby("version")[list(metrics)].mean().rename(columns=metrics)
        table.insert(0, "n", scored.groupby("version")["id"].nunique())
        parts[section] = table
    if not parts:
        return None
    return pd.concat(parts, axis=1).reindex(versions).rename(index=version_label).round(3)


def compare_versions(versions, k):
    df = load_log()
    df = df[(df["k"] == k) & df["version"].isin(versions)]
    df = df.drop_duplicates(["version", "id"], keep="last")

    print(f"\n=== k={k}: all questions ===")
    print(version_table(df, versions).to_string())

    for qtype, group in df.groupby("type"):
        table = version_table(group, versions)
        print(f"\n=== k={k}: {qtype} ({group['id'].nunique()} questions) ===")
        print("no answer key, not scored" if table is None else table.to_string())
