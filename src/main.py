from config import CONFIG, SETTINGS
from eval import read_golden_dataset, simulation
from generate import conversation, system_prompt_chat
from ingest import format_text, load_embedded
from retrieve import has_ingredient, select_hybrid_retriever
from schema import RecipeChunk
from scorecard import compare_versions

EVALUATION = SETTINGS["evaluation"]


def follows_rule(recipe, rule):
    ingredients = recipe["TranslatedIngredients"].lower().replace("coconut milk", "coconut")
    recipe = {**recipe, "TranslatedIngredients": ingredients}
    return (
        recipe["TotalTimeInMins"] <= rule.get("max_minutes", float("inf"))
        and all(has_ingredient(recipe, item) for item in rule.get("with", []))
        and not any(has_ingredient(recipe, item) for item in rule.get("without", []))
    )


def print_answers(ids, data, k):
    questions = {q["id"]: q["question"] for q in read_golden_dataset()}
    for i in ids:
        results = select_hybrid_retriever(questions[i], data, k)
        rules = EVALUATION["answer_rules"].get(i)  # what every recipe in the answer must follow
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
    K = CONFIG["recipe_search"]["k"]
    VERSION = EVALUATION["version"]  # give it a new name in settings.json when you change retrieval_config.json

    data = load_embedded()

    if RUN_SIMULATION:
        simulation(data, K, VERSION)

    compare_versions([*EVALUATION["compare_with"], VERSION], K)

    if RUN_ANSWERS:
        print_answers(EVALUATION["answer_questions"], data, K)
