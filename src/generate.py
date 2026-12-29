from functools import lru_cache
import json

from dotenv import load_dotenv
from openai import OpenAI
from schema import AliasFilter, QueryFilter
from storage import fetch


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
- key_ingredients: main ingredients the user asks for, as plain English names found on an ingredient list, e.g. "prawn curry" -> ["prawn"], "biryani with coconut" -> ["coconut"]. Translate non-English words, e.g. "murgh" or "kokur" -> ["chicken"]. Do NOT add dish names, regional words or descriptions, e.g. "Ullikadala Pulusu" -> [], "pasta with roasted veggies" -> []. Keep those in query instead.
- excluded_ingredients: ingredients the user does NOT want, e.g. "no onion" -> ["onion"]
- cuisine_type: cuisine or region the user names, e.g. "a curry from Andhra" -> "Andhra". Do NOT infer cuisine from the dish. Use the closest label from the cuisine list below, e.g. "from Lucknow" -> "Lucknowi". If no label fits, set it to null.

### Rules
1. Extract a filter ONLY when the user explicitly states or strongly implies a constraint matching the fields above.
2. If no constraint applies, set the field to null, or to an empty list for the ingredient fields. Do NOT guess values.
3. For preparation_time_criteria, map synonyms to the closest option, e.g. "under", "within", "at most" -> "less than"; "over", "at least" -> "more than".
"""

# meal types share the Cuisine column in the data, they are not cuisines
MEAL_TYPES = {"Appetizer", "Brunch", "Dessert", "Dinner", "Lunch", "Side Dish", "Snack", "World Breakfast"}


def cuisine_labels():
    with open(fetch("data/recipes.json"), "r") as f:
        names = {r["Cuisine"] for r in json.load(f) if r["Cuisine"]}
    names = {n.replace("\ufeff", "").removesuffix(" Recipes").strip() for n in names}
    return sorted(names - MEAL_TYPES)


system_prompt_meta_data += "\n### Cuisine labels\n" + ", ".join(cuisine_labels()) + "\n"


system_prompt_alias_filters = """You are a query-routing assistant that translates user questions into a semantic search string and structured metadata filters.

### Fields to fill
- query: short search text for the dish. Keep wanted ingredients and cuisine. Leave out time limits and excluded ingredients.
- preparation_time_minutes: time limit in minutes, e.g. "under 20 minutes" -> 20. Only when the user gives a number or a clear duration. "quick", "fast" or "slow" alone is NOT a time limit -> null.
- preparation_time_criteria: how to apply the time limit: "less than", "more than" or "exactly". Fill it only when preparation_time_minutes is filled.
- key_ingredients: first ask yourself "What ingredients are there in the question?". Then add one group per ingredient the user names, INCLUDING an ingredient that is part of the dish name. Fix typos and recognise regional words. Start each group with the main ingredient name (the user's own word, spelled correctly), then its synonyms. Base the synonyms on the cuisine style of the question: always the English and Hindi names, plus the name used in that cuisine or region, e.g. "Tamil brinjal curry" -> [["brinjal", "eggplant", "baingan", "kathirikai"]], "gobi paratha" -> [["gobi", "cauliflower"]], "brocoli stir fry" -> [["broccoli"]]. A synonym is another name for the SAME ingredient, never a related one, e.g. margarine is not a synonym of butter. The dish itself is not an ingredient, and neither is a vague description, e.g. "khichdi" -> [], "crunchy green salad" -> [].
- excluded_ingredients: one group per ingredient the user does NOT want, same format and same synonym rules, e.g. "no onion" -> [["onion", "pyaz"]]. An allergy or intolerance is also an exclusion. When the user is allergic to something, or excludes a whole food family, the group must hold the family name and EVERY common ingredient that belongs to it or is made from it, as short separate names in English and Hindi, e.g. "allergic to seafood" -> [["seafood", "fish", "machli", "prawn", "shrimp", "jhinga", "crab", "lobster", "squid", "clam", "mussel", "oyster", "anchovy", "tuna", "salmon"]]
- cuisine_type: the cuisine or region the user names, followed by other names for it, e.g. "from Gujarat" -> ["Gujarati", "Gujarat"]. Do NOT infer cuisine from the dish. Empty list if none.
- excluded_cuisines: the cuisines or regions the user does NOT want, same format as cuisine_type, e.g. "anything but Greek" -> ["Greek", "Greece"]. Never put these in cuisine_type. Comparing two cuisines is not excluding one. Empty list if none.

### Rules
1. Extract a filter ONLY when the user explicitly states or strongly implies a constraint matching the fields above.
2. If no constraint applies, set the field to null, or to an empty list for the list fields. Do NOT guess values.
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


@lru_cache(maxsize=None)
def extract_alias_filters(question):
    response = client.responses.parse(
        model="gpt-5.4-mini",
        reasoning={"effort": "low"},
        input=[{"role": "system", "content": system_prompt_alias_filters}, {"role": "user", "content": question}],
        text_format=AliasFilter,
    )
    return response.output_parsed
