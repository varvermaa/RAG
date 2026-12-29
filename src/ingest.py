from dotenv import load_dotenv
from openai import OpenAI

import numpy as np
import pandas as pd
from schema import RecipeChunk
from pydantic import ValidationError

import json

from config import MODELS
from storage import fetch, local_path, push


load_dotenv()
client = OpenAI(timeout=MODELS["timeout_seconds"])  # the default waits 10 minutes

# files (paths are in settings.json)
# recipe_vectors: float16 matrix, one row per recipe. recipes: the recipe fields, in the same order
# {kind}_names: [{"name", "recipes"}], recipes are row numbers in the recipes file. {kind}_vectors: their vectors
# kind is "ingredient" (made by build_ingredient_names.py) or "cuisine"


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


def embedder(input):
    response = client.embeddings.create(model=MODELS["embedding"], input=input)
    return [item.embedding for item in response.data]


def save_embedded(records):
    # text-embedding-3-small returns float16-exact values, so float16 loses nothing (196 MB json -> 30 MB)
    original = np.array([r.pop("embedding") for r in records], dtype=np.float64)
    vectors = original.astype(np.float16)
    if not np.array_equal(vectors, original):
        raise ValueError("embeddings are not float16-exact: save them as float32 instead")
    np.save(local_path("recipe_vectors"), vectors)
    with open(local_path("recipes"), "w") as f:
        json.dump(records, f)
    push("recipe_vectors")
    push("recipes")


def load_embedded():
    vecs = np.load(fetch("recipe_vectors")).astype(np.float64).tolist()
    with open(fetch("recipes"), "r") as f:
        data = json.load(f)
    assert len(data) == len(vecs), f"{len(data)} recipes but {len(vecs)} vectors"
    for d, v in zip(data, vecs):
        d["embedding"] = v
    return data


def cuisine_text(label):
    return label.replace("\ufeff", "").removesuffix(" Recipes").strip()


def build_cuisine_names():
    with open(fetch("recipes"), "r") as f:
        labels = [cuisine_text(r["Cuisine"] or "") for r in json.load(f)]
    rows = [{"name": name, "recipes": [i for i, c in enumerate(labels) if c == name]} for name in sorted(set(labels)) if name]
    with open(local_path("cuisine_names"), "w", encoding="utf-8") as f:
        f.write("[\n" + ",\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n]\n")


def embed_names(kind):
    with open(fetch(f"{kind}_names"), "r", encoding="utf-8") as f:
        names = [row["name"] for row in json.load(f)]
    vectors = []
    size = MODELS["embedding_batch"]
    for start in range(0, len(names), size):
        vectors += embedder(names[start : start + size])
    np.save(local_path(f"{kind}_vectors"), np.array(vectors, dtype=np.float16))
    push(f"{kind}_names")
    push(f"{kind}_vectors")


def load_names(kind):
    # names, their vectors, and the URLs of the recipes that use each name
    with open(fetch(f"{kind}_names"), "r", encoding="utf-8") as f:
        rows = json.load(f)
    with open(fetch("recipes"), "r") as f:
        urls = [r["URL"] for r in json.load(f)]
    vectors = np.load(fetch(f"{kind}_vectors")).astype(np.float64)
    assert len(rows) == len(vectors), f"{len(rows)} names but {len(vectors)} vectors"
    return [row["name"] for row in rows], vectors, [{urls[i] for i in row["recipes"]} for row in rows]


def build_embeddings():
    df = extract_data(fetch("raw_recipes"))
    chunks, failed = create_chunks(df)

    batch_size = MODELS["recipe_embedding_batch"]

    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]

        clean_text = [format_text(i) for i in batch]
        vectors = embedder(clean_text)

        for c, v in zip(batch, vectors):
            c.embedding = v

    save_embedded([c.model_dump() for c in chunks])


if __name__ == "__main__":
    build_embeddings()
