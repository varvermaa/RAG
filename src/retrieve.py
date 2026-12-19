
from dotenv import load_dotenv
from openai import OpenAI

import pandas as pd
import numpy as np
import re
from rank_bm25 import BM25Okapi
from schema import RecipeChunk
from pydantic import ValidationError

from ingest import extract_data, create_chunks,format_text,embedder

import tiktoken
import json

load_dotenv()  # loads OPENAI_API_KEY from .env
client = OpenAI()


def select_static_retriever():
    df = extract_data('data/indian_recipes.csv')
    chunks, failed = create_chunks(df)
    clean_text = '\n'.join([format_text(i) for i in chunks[:3]])

    return clean_text

def select_bm_retriever(input):
    df = extract_data('data/indian_recipes.csv')
    chunks, failed = create_chunks(df)
    tokenized_corpus = []
    for c in chunks:
        value = f"{c.TranslatedRecipeName}, {c.Cleaned_Ingredients}, {c.Cuisine}, {c.TranslatedInstructions}"
        lower_value = value.lower()
        lower_value_reg = re.findall(r"[a-z]+", lower_value) 
        tokenized_corpus.append(lower_value_reg)

    context = BM25Okapi(tokenized_corpus)

    scores = context.get_scores(re.findall(r"[a-z]+", input.lower()))

    top = np.argsort(scores)[::-1][:10]

    if (scores.max()== 0):
        return ""
    else:
        top_val = '\n'.join([f"'score =' {i}, {chunks[i].TranslatedRecipeName}, {chunks[i].Cleaned_Ingredients}, {chunks[i].Cuisine}, {chunks[i].TranslatedInstructions}" for i in top])
        return top_val

def load_embedded(link):
    with open(link,"r") as f:
        data_json = json.load(f)
        return data_json


def select_embedding_retriever(input,data,k):
    q = np.array(embedder(input,"text-embedding-3-small")[0])

    c = np.array([d['embedding'] for d in data])

    scores = (c @ q) /(np.linalg.norm(c,axis =1) * np.linalg.norm(q))

    scores_sort = np.argsort(scores)[::-1][:k]

    buffer = []
    for i in scores_sort:
    #     val = f"{format_text(RecipeChunk(**data[i]))}"
        buffer.append({**data[i], "score": float(scores[i])})   # copy + similarity score, shared data stays untouched
    # buffer = '\n\n'.join(buffer)
    return buffer


# if __name__ == "__main__":
   
#    scores = select_embedding_retriever("chicken",load_embedded(),3)
#    print(scores)

