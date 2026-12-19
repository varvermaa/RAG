import json
import numpy as np
import pandas as pd

from eval import average_precision_at_k, read_golden_dataset


def scorecard(path="log.jsonl", run_id=None, by=("version", "k")):
    # Mean of each per-question metric, grouped by version and k.
    # Questions where a metric is None are skipped by mean(); "n" says how many were scored.
    df = pd.read_json(path, lines=True)
    if run_id is not None:
        df = df[df["run_id"] == run_id]
    # Cuisine recall is not logged per question: rebuild it from the logged lists.
    def cuisine_recall(row):
        exp = set(row["expected_cuisine"])
        if not exp:
            return np.nan
        return len(exp & set(row["retrieved_cuisines"])) / len(exp)
    df["cuisine_recall"] = df.apply(cuisine_recall, axis=1)
    # Cuisine AP recomputed from the logged lists with the recipe AP rule,
    # so older rows (logged with earlier definitions) use the current one.
    df["cuisine_average_precision"] = df.apply(
        lambda r: average_precision_at_k(r["retrieved_cuisines"], r["expected_cuisine"]), axis=1
    ).astype(float)

    grp = df.groupby(list(by))
    # Columns have two levels: section (n / recipe / cuisine) and metric.
    card = pd.concat({
        "n": pd.DataFrame({
            "questions": grp["id"].nunique(),
            "recipe_scored": grp["hit"].count(),
            "cuisine_scored": grp["cuisine_hit"].count(),
        }),
        "recipe": pd.DataFrame({
            "hit_rate": grp["hit"].mean(),
            "recall": grp["recall"].mean(),
            "precision": grp["precision"].mean(),
            "MRR": grp["reciprocal_rank"].mean(),
            "MAP": grp["average_precision"].mean(),
        }),
        "cuisine": pd.DataFrame({
            "hit_rate": grp["cuisine_hit"].mean(),
            "recall": grp["cuisine_recall"].mean(),
            "precision": grp["cuisine_precision"].mean(),
            "MRR": grp["cuisine_reciprocal_rank"].mean(),
            "MAP": grp["cuisine_average_precision"].mean(),
        }),
    }, axis=1)
    return card.round(3)


def fmt(section, v):
    # counts as ints, metrics to 3 decimals, "-" = undefined (no questions scored)
    if pd.isna(v):
        return "-"
    return f"{int(v)}" if section == "n" else f"{v:.3f}"


PRIMARY = ["recall", "MAP", "MRR"]             # headline retrieval metrics
SECONDARY = ["hit_rate", "precision"]          # diagnostics


def pick(table, metrics):
    # keep the n counts plus the chosen metrics, in that order, for recipe and cuisine
    cols = [c for c in table.columns if c[0] == "n"]
    cols += [(sec, m) for sec in ("recipe", "cuisine") for m in metrics if (sec, m) in table.columns]
    return table[cols]


def show(title, table):
    t = table.T  # rows = (section, metric)
    out = pd.DataFrame(
        {c: [fmt(sec, v) for (sec, _), v in t[c].items()] for c in t.columns},
        index=t.index,
    )
    print(f"\n=== {title} ===")
    print(out.to_string())


def print_scorecard(version, path="log.jsonl", metrics=PRIMARY):
    # metrics=PRIMARY shows recall, MAP, MRR; pass PRIMARY + SECONDARY for everything
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", None)

    # Table 1: all questions, metrics x k
    overall = pick(scorecard(path), metrics)
    show(f"{version}: all questions (metrics x k)", overall.loc[version])

    # Tables 2..: one per k, metrics x question type
    by_type = pick(scorecard(path, by=("version", "k", "type")), metrics)
    for k_val in sorted(by_type.loc[version].index.get_level_values("k").unique()):
        show(f"{version}, k={k_val}: by type (metrics x type)", by_type.loc[(version, k_val)])


COMMON_FIELDS = ["id", "question", "type", "k", "version", "run_id", "timestamp"]
RECIPE_FIELDS = ["correct_answer", "output_answer", "recall", "precision",
                 "average_precision", "reciprocal_rank", "hit"]
CUISINE_FIELDS = ["expected_cuisine", "retrieved_cuisines", "cuisine_precision", "cuisine_hit",
                  "cuisine_average_precision", "cuisine_reciprocal_rank"]
SCORE_FIELDS = ["retrieved_scores", "top_score"]


def inspect(version, qtype=None, k=10, section="both", ids=None, path="log.jsonl",
            golden="data/golden_set_v2.json"):
    # Print the raw log entries for the chosen questions, one block per entry, blank line between.
    #   version : log version label, e.g. "v2_g2"
    #   qtype   : question type, e.g. "inferred" (None = all types)
    #   k       : which run (1, 5 or 10; None = all)
    #   section : "recipe", "cuisine" or "both" -> which log fields to print
    #   ids     : optional list of question ids, e.g. ["q04", "q17"]
    df = pd.read_json(path, lines=True, dtype=False)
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

    # older log rows have no "question" field: fill it from the golden set
    questions = {q["id"]: q["question"] for q in read_golden_dataset(golden)}
    if "question" not in df.columns:
        df["question"] = None
    df["question"] = [q if isinstance(q, str) and q else questions.get(i, "")
                      for q, i in zip(df["question"], df["id"])]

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
