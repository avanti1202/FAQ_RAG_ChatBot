from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
import os, math
from dotenv import load_dotenv

load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise ValueError("OPENAI_API_KEY is not set. Add it to your .env file.")

embeddings = OpenAIEmbeddings()
vectorstore = FAISS.load_local("../faiss_index", embeddings, allow_dangerous_deserialization=True)

# Test queries
test_data = [
    {"query": "How do I reset my password?", "answer": "click 'Forgot Password'"},
    {"query": "How do I change my shipping address?", "answer": "update your shipping address"},
    {"query": "Do you offer international shipping?", "answer": "ship to over 50 countries"},
]

k = 3  # top-k docs

# Metrics
def precision_at_k(retrieved, relevant, k):
    return sum([1 for doc in retrieved[:k] if relevant.lower() in doc.lower()])/k

def recall_at_k(retrieved, relevant):
    return sum([1 for doc in retrieved if relevant.lower() in doc.lower()])/1

def mrr_at_k(retrieved, relevant, k):
    for idx, doc in enumerate(retrieved[:k], start=1):
        if relevant.lower() in doc.lower():
            return 1/idx
    return 0

def dcg_at_k(retrieved, relevant, k):
    return sum([(2**(1 if relevant.lower() in doc.lower() else 0) -1)/math.log2(i+2) 
                for i, doc in enumerate(retrieved[:k])])

def ndcg_at_k(retrieved, relevant, k):
    return dcg_at_k(retrieved, relevant, k)/1  # only one relevant doc

# Evaluate
for item in test_data:
    query = item["query"]
    relevant = item["answer"]
    retrieved_docs = vectorstore.similarity_search(query, k=k)
    retrieved_texts = [doc.page_content for doc in retrieved_docs]

    print(f"Query: {query}")
    print(f"Retrieved top-{k} docs: {retrieved_texts}")
    print(f"Precision@{k}: {precision_at_k(retrieved_texts, relevant, k):.2f}, "
          f"Recall@{k}: {recall_at_k(retrieved_texts, relevant):.2f}, "
          f"MRR@{k}: {mrr_at_k(retrieved_texts, relevant, k):.2f}, "
          f"nDCG@{k}: {ndcg_at_k(retrieved_texts, relevant, k):.2f}")
    print("-"*60)
