from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, OpenAI
from dotenv import load_dotenv
import os

from util import mmr_rerank 

load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise ValueError("OPENAI_API_KEY is not set. Add it to your .env file.")

# Load FAISS & LLM
embeddings = OpenAIEmbeddings()
vectorstore = FAISS.load_local("../faiss_index", embeddings, allow_dangerous_deserialization=True)
llm = OpenAI(temperature=0)

# Example usage
query = "How do I reset my password?"
top_docs = vectorstore.similarity_search(query, k=5)
reranked_docs = mmr_rerank(query, top_docs, embeddings, lambda_param=0.5, top_k=3)

for i, doc in enumerate(reranked_docs):
    print(f"{i+1}: {doc.page_content[:150]}...")
