from app import conversation
from retrieve import select_static_retriever,select_bm_retriever,load_embedded,select_embedding_retriever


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

def main_test_embed(data,k):
    print(f"user:")
    user_input = input()
    context = select_embedding_retriever(user_input,data,k)
    print(f"agent: {conversation(user_input,context)}")
    
if __name__ == "__main__":
    data = load_embedded()
    main_test_embed(data,4)
