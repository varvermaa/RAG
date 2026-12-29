# Vanilla RAG

> **Authorship:** I designed the experiments, test questions and evaluation decisions. Claude wrote much of the filtering, hybrid search and comparison code with my direction, and acted as a tutor. Commits that include AI-made changes carry a `Co-Authored-By` trailer.

A basic retrieval-augmented generation (RAG) recipe chatbot over ~5,900 Indian recipes.
It starts as **Vanilla RAG** (v2: embedding search only) and grows into **Hybrid RAG with hard filters** (v12: metadata filters first, then embedding + keyword search). Every version is scored on the same 39 test questions (`golden_set_v2.json`, stored in S3).

**Result:** v12 finds a right answer in the top 5 for all 31 scored questions and ranks it higher than v4 (recipe MRR 0.938 → 0.979). Its language model costs about **9x less** than the one it replaced: $0.42 instead of $3.81 per 1,000 questions.

![Retrieval scores by version](results/version_comparison.png)

## From Vanilla RAG to Hybrid RAG

| Version | Filters | Search | Filter and answer model |
|---|---|---|---|
| **v2** Vanilla RAG | None | Embedding | `gpt-5.4-mini` (answers only) |
| v3 | Strict: remove every recipe that doesn't match the exact words | Embedding | `gpt-5.4-mini` |
| **v4** Hybrid RAG | Soft: a matching cuisine or ingredient adds points | Embedding + BM25 | `gpt-5.4-mini` |
| v11 | Hard: remove recipes, but match by meaning and synonyms | Embedding + BM25 | `gpt-5.4-mini` |
| **v12** (current) | Same as v11 | Same as v11 | **`gpt-6-luna`** |

v5 to v10 were experiments on the way to v11.

How v12 works, with the settings used at each step:

![v12 pipeline with its settings](results/architecture.png)

The same hybrid search finds ingredient names, cuisine names and recipes. Each search adds `weight / (c + rank)` points. For recipes, `c = 10` and the weights are 0.7 for embedding (`beta`) and 0.3 for BM25. The settings for every step are in `src/retrieval_config.json`.

## Results

All scores use the top 5 results. Precision divides by 5 even when fewer results come back, so a version can't score higher by returning less.

**Overall** (31 questions with a known answer: scored on the recipe when the question has one, otherwise on the cuisine)

| | Questions | Hit rate | MRR |
|---|---|---|---|
| v2 embedding | 31 | 0.968 | 0.906 |
| v3 strict filters | 31 | 0.774 | 0.750 |
| v4 soft filters + hybrid | 31 | 0.968 | 0.952 |
| v11 hard filters + hybrid, `gpt-5.4-mini` | 31 | 0.935 | 0.919 |
| **v12 hard filters + hybrid, `gpt-6-luna`** | 31 | **1.000** | **0.984** |

**Recipe level** (24 questions with a known recipe)

| | Hit rate | Recall | Precision | MAP | MRR |
|---|---|---|---|---|---|
| v2 | 0.958 | 0.938 | 0.292 | 0.872 | 0.899 |
| v3 | 0.708 | 0.688 | 0.233 | 0.649 | 0.677 |
| v4 | 0.958 | 0.929 | 0.292 | 0.908 | 0.938 |
| v11 | 0.917 | 0.856 | 0.283 | 0.836 | 0.896 |
| **v12** | **1.000** | **0.940** | **0.317** | **0.919** | **0.979** |
| Change, v4 to v12 | +0.042 | +0.011 | +0.025 | +0.011 | +0.042 |

**Cuisine level** (11 questions with a known cuisine)

| | Hit rate | Precision | MAP | MRR |
|---|---|---|---|---|
| v2 | **1.000** | 0.545 | 0.695 | 0.894 |
| v3 | 0.727 | 0.509 | 0.727 | 0.727 |
| v4 | **1.000** | 0.564 | 0.765 | 0.955 |
| v11 | **1.000** | **0.618** | **0.828** | **1.000** |
| **v12** | **1.000** | **0.618** | 0.811 | **1.000** |
| Change, v4 to v12 | 0 | +0.055 | +0.046 | +0.045 |

Hit rate: did any right answer appear in the top 5? Recall: were all the right recipes found? Precision: how many of the 5 results are right? MAP: are the right results near the top? MRR: how high is the first right result?

### Cutting the model cost (v12)

The language model runs twice per question: once to extract the filters and once to write the answer. I tested cheaper models for the filter step, the one that decides which recipes are found.

| Model | Filter cost per 1,000 questions | Filters fully right | Recipe recall | Recipe MRR |
|---|---|---|---|---|
| `gpt-5.4-mini` (v11) | $1.41 | 98% | 0.894 | 0.938 |
| **`gpt-6-luna` (v12)** | **$0.16** | **98%** | **0.937** | **0.979** |
| `gpt-oss-120b` (Bedrock) | $0.41 | 98% | 0.865 | 0.917 |
| `gpt-5.4-nano` | $0.38 | 87% | 0.698 | 0.750 |
| `gpt-5.6-luna` | $0.28 | 85% | 0.790 | 0.833 |
| Qwen3 32B (Bedrock) | $0.21 | 76% | 0.723 | 0.740 |

The first two rows are averages of 4 runs, the others are single runs. "Filters fully right" is measured on 54 questions: the 39 test questions plus 15 extra ones.

**Decision:** use `gpt-6-luna` for both steps. Filters and answer together cost about $0.42 per 1,000 questions, down from $3.81, and no quality was lost in these tests. Costs come from measured token counts and list prices in December 2026, and leave out embeddings.

**Cheapest was not always good enough.** Every other model here also cost less than `gpt-5.4-mini`, but found fewer of the right recipes.

### Why hard filters failed in v3 and work now

v3 compared exact words, so it deleted right answers. "Lucknowi Murgh Biryani" was removed because the data labels it `Awadhi`, and a chicken in yogurt recipe was removed because it lists "curd".

v11 and v12 also remove recipes, but first look up what the data calls each thing. The LLM adds synonyms (yogurt, curd, dahi), and hybrid search finds the closest ingredient and cuisine names.

### The trade-off: v4 vs v12

**What got better.** For "ho ta maek timati sup" (tomato soup with typos), v4 found nothing right and v12 puts a right recipe first. For "How to make Chinese vegetarian sushi?", the right recipe moved from rank 2 to rank 1.

**What got worse.** "Is lucknow biryani better than hyderabadi biryani?" has five right recipes: v4 finds four, v12 finds three. For "A dessert made from almonds and ghee", the right recipe fell from rank 1 to rank 2.

**Keep in mind:**

- The test set is small. Only 4 of the 24 recipe questions differ between v4 and v12.
- Scores move between runs, because the LLM doesn't always return the same filters. Over 4 runs, recipe MRR ranged from 0.938 to 1.000 with `gpt-6-luna` and from 0.896 to 1.000 with `gpt-5.4-mini`. The v11 row above is one of the weaker runs.
- The settings and the model were chosen with the help of the test questions, so scores on new questions may be lower.
- "Without milk" can still return dairy, so do not rely on it for allergies.

See the [full evaluation](docs/evaluation.md) for metric definitions and a closer look at v2 and v4.

## Next steps

1. Exclude all dairy for "without milk", and meat and fish for "vegetarian".
2. Score the rule-based questions by the share of results that follow the rule.
3. Add new test questions and check the settings on them without tuning.
4. Try a reranker on the top 50 results.

## Setup

1. Create a `.env` file with `OPENAI_API_KEY=...` and `AWS_PROFILE=...`
2. Score the current version, then print the comparison and sample answers, from the project root:
   `uv run src/main.py`
3. Redraw the chart and the pipeline diagram:
   `uv run --with matplotlib src/plot_versions.py`
   `uv run --with matplotlib src/plot_architecture.py`

Each run of `src/main.py` scores the version named in `src/settings.json`, adds rows to `log.jsonl` and uploads it to S3. Set `RUN_SIMULATION = False` to only print the comparison. Models, file paths and version names are in `src/settings.json`.

To rebuild the embeddings (calls the OpenAI API, costs a small fee): `uv run src/ingest.py`

## Data

Data, test questions and logs are not in git. They live in a private S3 bucket, and `src/storage.py` downloads a file the first time the code needs it.

| File | S3 key | What it is |
|---|---|---|
| `data/indian_recipes.csv` | `raw/` | The recipes (11 MB) |
| `data/embeddings.npy`, `data/recipes.json` | `embeddings/` | Embeddings as float16 (18 MB) plus recipe fields (12 MB). The API returns float16-exact values, so nothing is lost compared with the old 196 MB JSON |
| `data/cuisine_names.*`, `data/ingredient_names.*` | `embeddings/` | The 82 cuisine and 2,567 ingredient names in the data, the recipes that use each one, and their embeddings. The filters match against these |
| `data/golden_set_v2.json`, `tests/stable_questions.json` | `eval/` | Test questions and the questions CI protects |
| `data/golden_filters.json`, `data/golden_cuisines.json`, `data/golden_cuisine_questions.json` | `eval/` | The right filters and cuisine names for test questions, used to tune the filters |
| `log.jsonl` | `logs/` | Every eval run. S3 versioning keeps each old copy |

Without access to the bucket, `src/extract_data.py` downloads the source dataset from Kaggle. It comes from the Archana's Kitchen recipe dataset. Check its license before reuse.
