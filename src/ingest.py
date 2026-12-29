from dotenv import load_dotenv
from openai import OpenAI

import numpy as np
import pandas as pd
from schema import RecipeChunk
from pydantic import ValidationError

import json

from storage import fetch, push


load_dotenv()
client = OpenAI()

VECTORS = "data/embeddings.npy"  # float16 matrix, one row per recipe
RECIPES = "data/recipes.json"  # recipe fields, same order as VECTORS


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
        f"Ingredients: {chunk.Cleaned_Ingredients}\n"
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
