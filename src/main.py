from app import conversation
from retrieve import select_static_retriever,select_bm_retriever,load_embedded,select_embedding_retriever
from eval import simulation
from utils import print_scorecard, inspect

def main_test_static():
    print(f"user:")
    user_input = input()
    context = select_static_retriever()
    print(f"agent: {conversation(user_input,context)}")

def main_test_bm():
    print(f"user:")
    user_input = input()
    context = select_bm_retriever(user_input)
    print(f"agent: {conversation(user_input,context)}")

def main_test_embed(data,k): #V0: takes user input
    print(f"user:")
    user_input = input()
    context = select_embedding_retriever(user_input,data,k)
    print(f"agent: {conversation(user_input,context)}")


if __name__ == "__main__":
    RUN_SIMULATION = True  # True appends new rows to log.jsonl

    # if RUN_SIMULATION:
    #     k = [1, 5, 10]
    #     data = load_embedded("data/embedded_recipes.json")
    #     for i in k:
    #         simulation(data, i, "v2_g2", "data/golden_set_v2.json")
    # print_scorecard("v2_g2")

    # deep dive: version, question type, k, section ("recipe" / "cuisine" / "both"), optional ids
    inspect("v2_g2",ids = ["q31"] , k=10, section="both")
    