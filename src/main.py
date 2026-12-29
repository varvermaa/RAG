from generate import conversation, system_prompt_chat
from retrieve import (
    select_static_retriever,
    select_bm_retriever,
    select_embedding_retriever,
    select_filtered_retriever,
    select_hybrid_retriever,
    select_vocab_retriever,
    apply_filters,
)
from ingest import format_text, load_embedded
from schema import QueryFilter, RecipeChunk
from eval import simulation, read_golden_dataset
from metrics import time_precision
from scorecard import compare_versions, compare_questions


def main_test_static():
    print("user:")
    user_input = input()
    context = select_static_retriever()
    print(f"agent: {conversation(user_input, system_prompt=system_prompt_chat, context=context)}")


def main_test_bm():
    print("user:")
    user_input = input()
    context = select_bm_retriever(user_input)
    print(f"agent: {conversation(user_input, system_prompt=system_prompt_chat, context=context)}")


def main_test_embed(data, k, system_prompt):
    print("user:")
    user_input = input()
    context = select_embedding_retriever(user_input, data, k)
    print(f"agent: {conversation(user_input, system_prompt=system_prompt, context=context)}")


def compare_retrievers(question, max_minutes, data, k=5):
    print(f"Question: {question}")
    for retriever in [select_embedding_retriever, select_filtered_retriever]:
        results = retriever(question, data, k)
        print(f"\n{retriever.__name__}: time precision = {time_precision(results, max_minutes)}")
        for r in results:
            print(f"  {r['TotalTimeInMins']} min | {r['Cuisine']} | {r['TranslatedRecipeName']}")


FILTER_QUESTIONS = ["q31", "q10", "q32", "q33", "q35", "q17", "q30", "q34"]


ANSWER_QUESTIONS = ["q31", "q32", "q33", "q03", "q05", "q34", "q35", "q36"]

RULES = {
    "q31": {
        "preparation_time_minutes": 30,
        "preparation_time_criteria": "less than",
        "excluded_ingredients": ["chicken", "mutton", "fish", "prawn"],
    },
    "q32": {"key_ingredients": ["paneer"], "excluded_ingredients": ["onion"]},
    "q33": {"excluded_ingredients": ["milk", "curd", "yogurt", "cream", "cheese", "paneer"]},
}


def follows_rule(recipe, rules):
    ingredients = recipe["TranslatedIngredients"].lower().replace("coconut milk", "coconut")
    recipe = {**recipe, "TranslatedIngredients": ingredients}
    return bool(apply_filters([recipe], QueryFilter(query="", **rules)))


def print_answers(ids, data, k=5):
    questions = {q["id"]: q["question"] for q in read_golden_dataset("data/golden_set_v2.json")}
    for i in ids:
        results = select_vocab_retriever(questions[i], data, k)
        rules = RULES.get(i)
        print(f"\n=== {i} {questions[i]} ===")
        for rank, r in enumerate(results, start=1):
            check = "" if rules is None else "PASS | " if follows_rule(r, rules) else "FAIL | "
            print(
                f"  {rank}. {check}{r['TotalTimeInMins']} min | {r['Cuisine']} | {r['TranslatedRecipeName'].strip()}"
            )
        if rules:
            print(f"  rule precision: {sum(follows_rule(r, rules) for r in results)}/{len(results)}")

        context = "\n\n".join(
            f"{format_text(RecipeChunk(**r))}\nTime: {r['TotalTimeInMins']} minutes" for r in results
        )
        print(f"\nAnswer: {conversation(questions[i], system_prompt_chat, context)}")


if __name__ == "__main__":
    RUN_SIMULATION = True
    RUN_ANSWERS = True
    K = 5
    # v11: all other settings are in retrieval_config.json
    VERSIONS = {"v11_g2_synonyms_beta0.7": {"beta": 0.7}}

    data = load_embedded()

    if RUN_SIMULATION:
        for version, params in VERSIONS.items():
            simulation(data, K, version, "data/golden_set_v2.json", select_vocab_retriever, **params)

    compare_versions(["v4_g2_beta0.7", "v10_g2_vocab_beta0.7", *VERSIONS], k=K)
    # compare_questions("v4_g2_beta0.7", "v5_g2_beta0.7", FILTER_QUESTIONS, k=K)

    if RUN_ANSWERS:
        print_answers(ANSWER_QUESTIONS, data, k=K)
