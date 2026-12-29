# Evaluation details

Back to the [README](../README.md). All scores use the top 5 results on the 39 test questions (`golden_set_v2.json`, stored in S3). v2 is Vanilla RAG and v4 is Hybrid RAG.

## Metrics

- **Recall:** were the right recipes found?
- **Precision:** how many of the 5 results are right? It divides by 5 even when fewer come back, and an empty result scores 0. Most questions have one right recipe, so 0.2 is often the maximum.
- **MAP:** are all the right recipes near the top? Divides by the number of right recipes.
- **MRR:** how high is the first right recipe?
- **Cuisine precision:** how many of the 5 results are from the right cuisine?
- **Cuisine MAP:** are the right-cuisine results near the top? Every result from that cuisine counts. It divides by 5, or by the number of recipes in that cuisine if there are fewer (Burmese has only 1).

Questions with no known answer (rules or no match in the data) get no score instead of 0, so they don't pull the averages down.

These follow the standard definitions in [ranx](https://amenra.github.io/ranx/metrics) and trec_eval.

## Scores by question type

| Type | Questions | MAP v2 | MAP v4 | MRR v2 | MRR v4 |
|---|---|---|---|---|---|
| Inferred (describes a dish) | 10 | 0.792 | **0.930** | 0.858 | **1.000** |
| Exact name | 7 | 1.000 | 1.000 | 1.000 | 1.000 |
| Typo | 4 | 0.750 | 0.750 | 0.750 | 0.750 |
| Wrong cuisine on purpose | 3 | **1.000** | 0.833 | **1.000** | 0.833 |

## How sure are these results?

- **The test set is small.** Between v2 and v4, MAP went up on 3 questions and down on 2. This is a promising direction, not proof.
- **`beta` and `c` were chosen using the same 39 questions,** so scores on new questions may be lower.
- **8 questions are not in these scores.** They have rules to follow ("under 30 minutes") or no right answer in the data.

## Known issues

- **"Without milk" still returns dairy.** The filter excludes the word "milk" but not yogurt, cream, cheese or ghee. Do not rely on it for allergies.
- **"Vegetarian" is not enforced.** There is no diet column, so a chicken curry can appear in the top 5.
- **Answers can repeat unwanted ingredients.** A "no onion" answer suggested serving with pyaz (onion), copied from the recipe text.
- **Wrong-cuisine questions slipped.** For "Chinese vegetarian sushi", the right recipe fell from rank 1 to rank 2.
