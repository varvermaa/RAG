from functools import lru_cache

from dotenv import load_dotenv
from openai import OpenAI
from schema import QueryFilter


load_dotenv()

client = OpenAI()

system_prompt_chat = """You are a recipe chatbot.
Answer only from the recipes provided explaing to the user in a simple manner what to do.
If none of the recipes match the question, say so in one sentence and stop.
Do not list other recipes.
Give ingredients, measurements and step-by-step instructions."""


system_prompt_meta_data = """You are a query-routing assistant that translates user questions into a semantic search string and structured metadata filters.

### Fields to fill
- query: short search text for the dish. Keep wanted ingredients and cuisine. Leave out time limits and excluded ingredients.
- preparation_time_minutes: time limit in minutes, e.g. "under 1 hour" -> 60
- preparation_time_criteria: how to apply the time limit: "less than", "more than" or "exactly". Fill it only when preparation_time_minutes is filled.
- key_ingredients: every ingredient the user names, even when it is part of the dish name, e.g. "biryani with coconut" -> ["coconut"], "prawn curry" -> ["prawn"]
- excluded_ingredients: ingredients the user does NOT want, e.g. "no onion" -> ["onion"]
- cuisine_type: cuisine or region the user names, e.g. "a curry from Andhra" -> "Andhra". Do NOT infer cuisine from the dish.

### Rules
1. Extract a filter ONLY when the user explicitly states or strongly implies a constraint matching the fields above.
2. If no constraint applies, set the field to null, or to an empty list for the ingredient fields. Do NOT guess values.
3. For preparation_time_criteria, map synonyms to the closest option, e.g. "under", "within", "at most" -> "less than"; "over", "at least" -> "more than".
"""


def conversation(question, system_prompt, context=None):
    if context is None:
        user_prompt = f"Question: {question}"
    else:
        user_prompt = f"Recipes:{context}\nQuestion: {question}"

    response = client.responses.create(
        model="gpt-5.4-mini",
        reasoning={"effort": "low"},
        input=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
    )
    return response.output_text


@lru_cache(maxsize=None)
def extract_filters(question):
    response = client.responses.parse(
        model="gpt-5.4-mini",
        reasoning={"effort": "low"},
        input=[{"role": "system", "content": system_prompt_meta_data}, {"role": "user", "content": question}],
        text_format=QueryFilter,
    )
    return response.output_parsed
