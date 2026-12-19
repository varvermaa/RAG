"""Fast check: the questions that pass in the baseline must still pass in the latest run.

No API calls and no embeddings: it reads log.jsonl, takes the most recent run
(the one about to be pushed) at the baseline k, and checks each stable question.
Run locally with:  uv run pytest
"""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
STABLE = json.loads((ROOT / "tests" / "stable_questions.json").read_text())
K = STABLE["k"]
STABLE_IDS = [q for ids in STABLE["stable"].values() for q in ids]


def latest_run():
    # most recent run in the log = rows with the newest timestamp, at the baseline k
    rows = [json.loads(line) for line in (ROOT / "log.jsonl").read_text().splitlines() if line.strip()]
    newest = max(r["timestamp"] for r in rows)
    run = {r["id"]: r for r in rows if r["timestamp"] == newest and r["k"] == K}
    assert run, f"latest run has no rows at k={K}"
    return run


RUN = latest_run()
VERSION = next(iter(RUN.values()))["version"]


def test_known_failures_are_not_in_stable_set():
    assert not set(STABLE_IDS) & set(STABLE["known_failures"])


@pytest.mark.parametrize("qid", STABLE_IDS)
def test_stable_question_still_passes(qid):
    assert qid in RUN, f"{qid} missing from latest run ({VERSION})"
    r = RUN[qid]
    if r.get("correct_answer"):
        assert r["reciprocal_rank"] == 1, (
            f"{qid} ({VERSION}): first right recipe no longer at rank 1. top 3: {r['output_answer'][:3]}")
        assert r["recall"] == 1, (
            f"{qid} ({VERSION}): not every expected recipe found in top {K}")
    if r.get("expected_cuisine"):
        assert r["cuisine_reciprocal_rank"] == 1, (
            f"{qid} ({VERSION}): right cuisine no longer at rank 1. top 3: {r['retrieved_cuisines'][:3]}")
