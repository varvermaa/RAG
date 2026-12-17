from dotenv import load_dotenv
from openai import OpenAI
# import pandas as pd
# pd.set_option('display.max_colwidth', None)


load_dotenv()  # loads OPENAI_API_KEY from .env

client = OpenAI()

system_prompt = """You are a recipe chatbot.
Answer only from the recipes provided explaing to the user in a simple manner what to do.
If none of the recipes match the question, say so in one sentence and stop.
Do not list other recipes.
Give ingredients, measurements and step-by-step instructions."""

def conversation(question,context):
    
    user_prompt = f"""Recipes:{context}
    Question: {question}"""


    response = client.responses.create(
        model="gpt-5.4-mini",
        reasoning={"effort": "low"},
        input=[{"role": "system", "content": system_prompt},
               {"role": "user", "content": user_prompt}]
    )
    return response.output_text


