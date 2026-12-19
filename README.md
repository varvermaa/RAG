# Vanilla RAG

> **Authorship:** most of the code in this repo is human-written. Claude was used as a tutor and reviewer, and for a few small edits (the pydantic config in `schema.py`, `.gitignore`, packaging metadata and this README). Commits that include AI-made changes carry a `Co-Authored-By` trailer.

A basic retrieval-augmented generation (RAG) recipe chatbot over ~5,900 Indian recipes.
It compares three retrievers behind the same interface:

| Retriever | How it picks recipes |
|---|---|
| Static | First 3 recipes in the file (baseline floor) |
| BM25 | Keyword scoring (`rank_bm25`) |
| Embedding | Cosine similarity on `text-embedding-3-small` vectors |

## Setup

1. Create a `.env` file with `OPENAI_API_KEY=...`
2. Build the embeddings once (calls the OpenAI API, costs a small fee):
   `uv run src/ingest.py`
3. Run the chatbot from the project root:
   `uv run src/main.py`

`data/embedded_recipes.json` (187 MB) is not in the repo. Step 2 creates it.

## Data

`data/indian_recipes.csv` comes from the Archana's Kitchen recipe dataset. Check its license before reuse.

## Next steps: metadata filtering

Embeddings are good at matching meaning, but they don't follow rules. If a question says "under 30 minutes" or "no onion", the embedder still ranks by similarity and ignores the rule. In the next version I will filter on the recipe columns first, and then rank what is left.

8 of the 39 questions in the [golden dataset (v2)](data/golden_set_v2.json) can be fixed this way. I will work through them in this order:

| step | filter | column | question | what went wrong | filter to add |
|---|---|---|---|---|---|
| 1 | prep time | `TotalTimeInMins` | q31 "A vegetarian curry under 30 minutes" | 0 of 10 results are under 30 minutes | `TotalTimeInMins <= 30` |
| 2 | ingredients | `Cleaned-Ingredients` | q10 "biryani with coconut" | Chettinad Prawn Biryani is missing (rank 47 at k = 50) | must have coconut |
| 3 | ingredients | `Cleaned-Ingredients` | q32 "Something with paneer and no onion" | not scored yet | must have paneer, must not have onion |
| 4 | ingredients | `Cleaned-Ingredients` | q33 "A dessert I can make without milk" | not scored yet | must not have milk |
| 5 | recipe name | `TranslatedRecipeName` | q35 "A recipe for pizza with chicken manchuria" | returns chicken manchurian | name has pizza and manchurian |
| 6 | cuisine | `Cuisine` | q17 "Fried rice balls stuffed with cheese, Italian" | Arancini is at rank 3, behind a Continental dish | cuisine = Italian |
| 7 | cuisine | `Cuisine` | q30 "Something from Shandong cuisine" | the right recipe is at rank 2 | cuisine = Shandong |
| 8 | no content | any of the above | q34 "How to make eel sushi rolls?" (and q35 after step 5) | no eel recipe exists, but it returns vegetarian sushi | if a filter returns nothing, the bot says so instead of answering from loose matches |

Things to watch while building this:

- q32 and q33 are not scored yet because they have many valid answers and no answer key. I will add a rule to the golden set (for example `max_time_mins: 30` or `must_not_have: ["onion"]`) and score the share of results that follow it.
- Ingredient words need synonyms and exceptions. Some paneer recipes say "cottage cheese", and coconut milk is not dairy.
- The cuisine filter must not break q37 to q39, where the question names the wrong cuisine on purpose ("Mexican arancini"). Filtering on "Mexican" would remove the right Italian recipe, so I will keep a fallback to the unfiltered top result.
- The cuisine questions q24 to q29 are already right at rank 1, but a cuisine filter should make the whole top 5 match the cuisine.
