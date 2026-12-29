import json
from collections import Counter

import numpy as np
import pandas as pd

from storage import fetch

from eval import read_golden_dataset
from metrics import precision_at_k, cuisine_average_precision_at_k


def as_list(v):
    return v if isinstance(v, list) else []


def load_log(path="log.jsonl", dtype=True):
    df = pd.read_json(fetch(path), lines=True, dtype=dtype)

    # rescore every run with the current metric definitions, so old and new runs compare
    with open(fetch("data/recipes.json"), "r") as f:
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


def scorecard(path="log.jsonl", run_id=None, by=("version", "k")):
    df = load_log(path)
    if run_id is not None:
        df = df[df["run_id"] == run_id]

    def cuisine_recall(row):
        exp = set(row["expected_cuisine"])
        if not exp:
            return np.nan
        return len(exp & set(row["retrieved_cuisines"])) / len(exp)

    df["cuisine_recall"] = df.apply(cuisine_recall, axis=1)

    grp = df.groupby(list(by))
    card = pd.concat(
        {
            "n": pd.DataFrame(
                {
                    "questions": grp["id"].nunique(),
                    "recipe_scored": grp["hit"].count(),
                    "cuisine_scored": grp["cuisine_hit"].count(),
                }
            ),
            "recipe": pd.DataFrame(
                {
                    "hit_rate": grp["hit"].mean(),
                    "recall": grp["recall"].mean(),
                    "precision": grp["precision"].mean(),
                    "MRR": grp["reciprocal_rank"].mean(),
                    "MAP": grp["average_precision"].mean(),
                }
            ),
            "cuisine": pd.DataFrame(
                {
                    "hit_rate": grp["cuisine_hit"].mean(),
                    "recall": grp["cuisine_recall"].mean(),
                    "precision": grp["cuisine_precision"].mean(),
                    "MRR": grp["cuisine_reciprocal_rank"].mean(),
                    "MAP": grp["cuisine_average_precision"].mean(),
                }
            ),
        },
        axis=1,
    )
    return card.round(3)


def fmt(section, v):
    if pd.isna(v):
        return "-"
    return f"{int(v)}" if section == "n" else f"{v:.3f}"


PRIMARY = ["recall", "MAP", "MRR"]
SECONDARY = ["hit_rate", "precision"]


def pick(table, metrics):
    cols = [c for c in table.columns if c[0] == "n"]
    cols += [(sec, m) for sec in ("recipe", "cuisine") for m in metrics if (sec, m) in table.columns]
    return table[cols]


def show(title, table):
    t = table.T
    out = pd.DataFrame(
        {c: [fmt(sec, v) for (sec, _), v in t[c].items()] for c in t.columns},
        index=t.index,
    )
    print(f"\n=== {title} ===")
    print(out.to_string())


def print_scorecard(version, path="log.jsonl", metrics=PRIMARY):
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", None)

    overall = pick(scorecard(path), metrics)
    show(f"{version}: all questions (metrics x k)", overall.loc[version])

    by_type = pick(scorecard(path, by=("version", "k", "type")), metrics)
    for k_val in sorted(by_type.loc[version].index.get_level_values("k").unique()):
        show(f"{version}, k={k_val}: by type (metrics x type)", by_type.loc[(version, k_val)])


COMMON_FIELDS = ["id", "question", "type", "k", "version", "run_id", "timestamp"]
RECIPE_FIELDS = [
    "correct_answer",
    "output_answer",
    "recall",
    "precision",
    "average_precision",
    "reciprocal_rank",
    "hit",
]
CUISINE_FIELDS = [
    "expected_cuisine",
    "retrieved_cuisines",
    "cuisine_precision",
    "cuisine_hit",
    "cuisine_average_precision",
    "cuisine_reciprocal_rank",
]
SCORE_FIELDS = ["retrieved_scores", "top_score"]


def inspect(
    version, qtype=None, k=10, section="both", ids=None, path="log.jsonl", golden="data/golden_set_v2.json"
):
    df = load_log(path, dtype=False)
    df = df[df["version"] == version]
    if k is not None:
        df = df[df["k"] == k]
    if qtype is not None:
        df = df[df["type"] == qtype]
    if ids is not None:
        df = df[df["id"].isin(ids)]
    if df.empty:
        print(f"No rows for version={version}, type={qtype}, k={k}, ids={ids}")
        return

    questions = {q["id"]: q["question"] for q in read_golden_dataset(golden)}
    if "question" not in df.columns:
        df["question"] = None
    df["question"] = [
        q if isinstance(q, str) and q else questions.get(i, "") for q, i in zip(df["question"], df["id"])
    ]

    fields = list(COMMON_FIELDS)
    if section in ("recipe", "both"):
        fields += RECIPE_FIELDS
    if section in ("cuisine", "both"):
        fields += CUISINE_FIELDS
    fields += SCORE_FIELDS

    for _, r in df.sort_values(["id", "k"]).iterrows():
        entry = {f: r[f] for f in fields if f in r.index}
        print(json.dumps(entry, indent=2, default=str, ensure_ascii=False))
        print()


METRICS = {
    "recall": "recall",
    "precision": "precision",
    "average_precision": "MAP",
    "reciprocal_rank": "MRR",
    "cuisine_precision": "cuisine_precision",
    "cuisine_reciprocal_rank": "cuisine_MRR",
}


def load_versions(old, new, k, path="log.jsonl"):
    df = load_log(path)
    df = df[(df["k"] == k) & df["version"].isin([old, new])]
    return df.drop_duplicates(["version", "id"], keep="last")


def compare_overall(old, new, k=5):
    df = load_versions(old, new, k)
    table = df.groupby("version")[list(METRICS)].mean().rename(columns=METRICS).T[[old, new]]
    table["change"] = table[new] - table[old]
    print(f"\n=== {old} vs {new}, k={k}: all questions ===")
    print(table.round(3).to_string())


def compare_questions(old, new, ids, k=5):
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


VERSION_NOTES = {
    "v2_g2": "embedding only",
    "v3_g2": "embedding + strict metadata filter",
    "v4_g2": "hybrid: embedding + BM25 + RRF, soft filter",
    "v7_g2_hard": "hybrid: hard filters first, then embedding + BM25 + RRF",
    "v8_g2_hard_original": "v7, but searches the original question",
    "v9_g2_hard_plain": "v7, plain English key ingredients only",
    "v10_g2_vocab": "hard filters on the data's own names, matched by embedding + aliases",
    "v11_g2_synonyms": "hard filters: ingredient synonyms + 20 closest names, 6 closest cuisines, exclusions, original ingredients column",
}


def version_label(version):
    note = VERSION_NOTES.get(version.split("_beta")[0])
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


def compare_versions(versions, k=5, path="log.jsonl"):
    df = load_log(path)
    df = df[(df["k"] == k) & df["version"].isin(versions)]
    df = df.drop_duplicates(["version", "id"], keep="last")

    print(f"\n=== k={k}: all questions ===")
    print(version_table(df, versions).to_string())

    for qtype, group in df.groupby("type"):
        table = version_table(group, versions)
        print(f"\n=== k={k}: {qtype} ({group['id'].nunique()} questions) ===")
        print("no answer key, not scored" if table is None else table.to_string())
