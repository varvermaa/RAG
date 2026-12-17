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
