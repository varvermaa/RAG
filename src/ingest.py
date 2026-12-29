from dotenv import load_dotenv
from openai import OpenAI

import numpy as np
import pandas as pd
from schema import RecipeChunk
from pydantic import ValidationError

import json
import re

from storage import fetch, push


load_dotenv()
client = OpenAI()

VECTORS = "data/embeddings.npy"  # float16 matrix, one row per recipe
RECIPES = "data/recipes.json"  # recipe fields, same order as VECTORS
VOCAB_VECTORS = "data/vocab.npy"  # one row per ingredient name or cuisine label
INGREDIENTS = "data/ingredient_names.json"
INGREDIENT_VECTORS = "data/ingredient_names.npy"
VOCAB = "data/vocab.json"  # [{"name", "kind"}], same order as VOCAB_VECTORS


def extract_data(url):
    df = pd.read_csv(url)
    df = df.drop(["Unnamed: 0", "image-url"], axis=1)
    return df


def create_chunks(df):
    chunks, failed = [], []

    for i, row in enumerate(df.to_dict("records")):
        try:
            chunks.append(RecipeChunk(**row))
        except ValidationError as e:
            failed.append((i, e.errors()[0]["loc"], e.errors()[0]["msg"]))
    return chunks, failed


def format_text(chunk: RecipeChunk) -> str:
    return (
        f"Recipe: {chunk.TranslatedRecipeName}\n"
        f"Cuisine: {chunk.Cuisine}\n"
        f"Ingredients: {chunk.TranslatedIngredients}\n"
        f"Instructions: {chunk.TranslatedInstructions}"
    )


def embedder(input, embedding_model):
    response = client.embeddings.create(model=embedding_model, input=input)
    return [item.embedding for item in response.data]


def save_embedded(records):
    # text-embedding-3-small returns float16-exact values, so float16 loses nothing (196 MB json -> 30 MB)
    original = np.array([r.pop("embedding") for r in records], dtype=np.float64)
    vectors = original.astype(np.float16)
    if not np.array_equal(vectors, original):
        raise ValueError("embeddings are not float16-exact: save them as float32 instead")
    np.save(VECTORS, vectors)
    with open(RECIPES, "w") as f:
        json.dump(records, f)
    push(VECTORS)
    push(RECIPES)


def load_embedded(vectors=VECTORS, recipes=RECIPES):
    vecs = np.load(fetch(vectors)).astype(np.float64).tolist()
    with open(fetch(recipes), "r") as f:
        data = json.load(f)
    assert len(data) == len(vecs), f"{len(data)} recipes but {len(vecs)} vectors"
    for d, v in zip(data, vecs):
        d["embedding"] = v
    return data


def ingredient_names(text):
    # "makki ka atta (yellow corn meal flour)" -> {"makki ka atta", "yellow corn meal flour"}
    names = set()
    for item in text.lower().split(","):
        for part in re.split(r"[()]", item):
            part = part.strip()
            if len(part) > 2:
                names.add(part)
    return names


def cuisine_text(label):
    return label.replace("\ufeff", "").removesuffix(" Recipes").strip()


def build_vocab(data):
    ingredients = sorted(set().union(*(ingredient_names(r["TranslatedIngredients"]) for r in data)))
    cuisines = sorted({r["Cuisine"] for r in data if r["Cuisine"]})
    vocab = [{"name": n, "kind": "ingredient"} for n in ingredients] + [{"name": c, "kind": "cuisine"} for c in cuisines]
    texts = ingredients + [cuisine_text(c) for c in cuisines]
    vectors = []
    for start in range(0, len(texts), 1000):
        vectors += embedder(texts[start : start + 1000], "text-embedding-3-small")
    np.save(VOCAB_VECTORS, np.array(vectors, dtype=np.float16))
    with open(VOCAB, "w") as f:
        json.dump(vocab, f)
    push(VOCAB_VECTORS)
    push(VOCAB)


def load_vocab():
    vectors = np.load(fetch(VOCAB_VECTORS)).astype(np.float64)
    with open(fetch(VOCAB), "r") as f:
        vocab = json.load(f)
    assert len(vocab) == len(vectors), f"{len(vocab)} names but {len(vectors)} vectors"
    return vocab, vectors


def load_ingredient_names():
    # clean ingredient names (made by build_ingredient_names.py), their vectors, and the recipes that use each name
    with open(fetch(INGREDIENTS), "r", encoding="utf-8") as f:
        rows = json.load(f)
    with open(fetch(RECIPES), "r") as f:
        urls = [r["URL"] for r in json.load(f)]
    names = [row["name"] for row in rows]
    vectors = np.load(fetch(INGREDIENT_VECTORS)).astype(np.float64)
    assert len(names) == len(vectors), f"{len(names)} names but {len(vectors)} vectors"
    return names, vectors, [{urls[i] for i in row["recipes"]} for row in rows]


def build_embeddings():
    embedding_model = "text-embedding-3-small"

    df = extract_data(fetch("data/indian_recipes.csv"))
    chunks, failed = create_chunks(df)

    batch_size = 100

    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]

        clean_text = [format_text(i) for i in batch]
        vectors = embedder(clean_text, embedding_model)

        for c, v in zip(batch, vectors):
            c.embedding = v

    save_embedded([c.model_dump() for c in chunks])


if __name__ == "__main__":
    build_embeddings()
