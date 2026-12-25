# Vanilla RAG

> **Authorship:** I designed the experiments, test questions and evaluation decisions. Claude wrote much of the filtering, hybrid search and comparison code with my direction, and acted as a tutor. Commits that include AI-made changes carry a `Co-Authored-By` trailer.

A basic retrieval-augmented generation (RAG) recipe chatbot over ~5,900 Indian recipes.
It starts as **Vanilla RAG** (v2: embedding search only) and grows into **Hybrid RAG** (v4: embedding + keyword search + metadata filters). Every version is scored on the same [39 test questions](data/golden_set_v2.json).

**Result:** hybrid search ranks the right recipe higher (MAP 0.872 → 0.908, MRR 0.899 → 0.938) at the cost of slightly lower recall (0.938 → 0.929).

![Retrieval scores by version](results/version_comparison.png)

## From Vanilla RAG to Hybrid RAG

| Version | Stage | How it finds recipes |
|---|---|---|
| **v2** | **Vanilla RAG** (starting point) | Cosine similarity on `text-embedding-3-small` vectors |
| v3 | Vanilla RAG + strict filter | An LLM extracts filters from the question, recipes that don't match are removed, and the rest are ranked by embedding |
| **v4** | **Hybrid RAG** (starts here) | Embedding and BM25 keyword search, combined with Reciprocal Rank Fusion (RRF) and softer filters |

How v4 works:

```
question -> LLM extracts filters
              |
              |-- time limit, excluded ingredients -> remove recipes that break them
              |                  |
              |                  |-- embedding search, top 50 --|
              |                  |-- BM25 search, top 50 -------|-- weighted RRF -> top 5 -> LLM answer
              |                                                 |
              |-- cuisine, wanted ingredients -> boost matches --|
```

Each search adds `weight / (c + rank)` points to a recipe, with `c = 10`. The weights are 0.7 for embedding (`beta`), 0.3 for BM25 and 0.25 for the boost.

## Results

Top 5 results. "Right dish" covers the 24 questions with a known recipe, and "right cuisine" the 11 with a known cuisine.

| | Recall | Precision | MAP | MRR | Cuisine precision | Cuisine MRR |
|---|---|---|---|---|---|---|
| **v2 Vanilla RAG** | **0.938** | 0.292 | 0.872 | 0.899 | 0.545 | 0.894 |
| v3 strict filter | 0.688 | 0.257 | 0.649 | 0.677 | **0.727** | 0.727 |
| **v4 Hybrid RAG** | 0.929 | 0.292 | **0.908** | **0.938** | 0.564 | **0.955** |
| Change, v2 to v4 | -0.008 | 0 | +0.037 | +0.038 | +0.018 | +0.061 |

### The trade-off: v2 vs v4

**What got better: ranking.** For "spicy and sweet drink", the right recipe moved from rank 4 to rank 1. For "Fried rice balls stuffed with cheese, Italian", it moved from rank 3 to rank 1.

**What got worse: a little recall.** The whole drop comes from one question. "Is lucknow biryani better than hyderabadi biryani?" has five right recipes, and v4 finds four of them.

**Why I accept it.** v4 still finds nearly all the right recipes and puts them higher, so the best match is more often the first thing the LLM reads.

### Why v3 failed

The strict filter followed the rules but deleted right answers. Six questions went from rank 1 to not found. For example, "Lucknowi Murgh Biryani" was removed because the data labels it `Awadhi`, and a chicken in yogurt recipe was removed because it lists "curd".

v4 therefore removes recipes only for time limits and excluded ingredients. A cuisine or wanted ingredient adds points instead.

**Keep in mind:** the test set is small (MAP went up on 3 questions and down on 2), and the weights were chosen on the same questions. "Without milk" can still return dairy, so do not rely on it for allergies. See the [full evaluation](docs/evaluation.md) for metric definitions, scores by question type and known issues.

## Next steps

1. Exclude all dairy for "without milk", and meat and fish for "vegetarian".
2. Score the rule-based questions by the share of results that follow the rule.
3. Add new test questions and check `beta` on them without tuning.
4. Try a reranker on the top 50 results.

## Setup

1. Create a `.env` file with `OPENAI_API_KEY=...`
2. Build the embeddings once (calls the OpenAI API, costs a small fee):
   `uv run src/ingest.py`
3. Print the version comparison and sample answers from the project root:
   `uv run src/main.py`
4. Redraw the chart:
   `uv run --with matplotlib src/plot_versions.py`

Set `RUN_SIMULATION = True` in `src/main.py` to score a new version. This adds rows to `log.jsonl`.

`data/embedded_recipes.json` (187 MB) is not in the repo. Step 2 creates it.

## Data

`data/indian_recipes.csv` comes from the Archana's Kitchen recipe dataset. Check its license before reuse.
