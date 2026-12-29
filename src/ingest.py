from dotenv import load_dotenv
from openai import OpenAI

import pandas as pd
from schema import RecipeChunk
from pydantic import ValidationError

import json

from storage import fetch, push


load_dotenv()
client = OpenAI()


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

    with open("data/embedded_recipes.json", "w") as f:
        json.dump([c.model_dump() for c in chunks], f)
    push("data/embedded_recipes.json")


if __name__ == "__main__":
    build_embeddings()
