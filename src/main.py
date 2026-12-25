from app import conversation, system_prompt_chat
from retrieve import (
    select_static_retriever,
    select_bm_retriever,
    load_embedded,
    select_embedding_retriever,
    select_filtered_retriever,
    select_hybrid_retriever,
    apply_filters,
)
from ingest import format_text
from schema import QueryFilter, RecipeChunk
from eval import simulation, time_precision, read_golden_dataset
from utils import compare_versions, compare_questions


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
    ingredients = recipe["Cleaned_Ingredients"].lower().replace("coconut milk", "coconut")
    recipe = {**recipe, "Cleaned_Ingredients": ingredients}
    return bool(apply_filters([recipe], QueryFilter(query="", **rules)))


def print_answers(ids, data, k=5):
    questions = {q["id"]: q["question"] for q in read_golden_dataset("data/golden_set_v2.json")}
    for i in ids:
        results = select_hybrid_retriever(questions[i], data, k)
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
    RUN_SIMULATION = False
    RUN_ANSWERS = True
    K = 5
    BETAS = [0.7]
    VERSIONS = {f"v5_g2_beta{beta}": beta for beta in BETAS}

    data = load_embedded("data/embedded_recipes.json")

    if RUN_SIMULATION:
        for version, beta in VERSIONS.items():
            simulation(data, K, version, "data/golden_set_v2.json", select_hybrid_retriever, beta=beta)

    compare_versions(["v2_g2", "v3_g2", "v4_g2_beta0.7"], k=K)
    # compare_questions("v4_g2_beta0.7", "v5_g2_beta0.7", FILTER_QUESTIONS, k=K)

    if RUN_ANSWERS:
        print_answers(ANSWER_QUESTIONS, data, k=K)
