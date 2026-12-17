from dotenv import load_dotenv
from openai import OpenAI

import pandas as pd
from schema import RecipeChunk
from pydantic import ValidationError

import tiktoken
import json




load_dotenv()  # loads OPENAI_API_KEY from .env
client = OpenAI()


def extract_data(url):
    df = pd.read_csv(url)
    df = df.drop(['Unnamed: 0', 'image-url'], axis=1)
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


def encoder(input, embedding_encoding, max_tokens=8000):  # the maximum for text-embedding-3-small is 8191
    encoding = tiktoken.get_encoding(embedding_encoding)
    return encoding.encode_batch(input)



def embedder(input, embedding_model):
    response = client.embeddings.create(
        model=embedding_model,
        input=input
    )
    return [item.embedding for item in response.data]

def build_embeddings():
    embedding_model = "text-embedding-3-small"
    embedding_encoding = "cl100k_base"


    df = extract_data('data/indian_recipes.csv')
    chunks, failed = create_chunks(df)

    batch_size = 100 

    for i in range(0, len(chunks),batch_size):
        batch = chunks[i:i+batch_size]

        clean_text = [format_text(i) for i in batch]
        tiki_chunk = encoder(clean_text, embedding_encoding)
        verctors = embedder(clean_text, embedding_model)

        for c,v in zip(batch,verctors):
            c.embedding = v

    with open("data/embedded_recipes.json","w") as f: 
        json.dump([c.model_dump() for c in chunks],f)

if __name__ == "__main__":
    build_embeddings()