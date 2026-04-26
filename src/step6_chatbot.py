from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain_openai import OpenAIEmbeddings, OpenAI
from dotenv import load_dotenv
import os

# Import shared rerank function
from util import mmr_rerank

load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise ValueError("OPENAI_API_KEY is not set.")

vectorstore_path = "../faiss_index"
k_retrieve = 10  # fetch more for reranking
k_rerank = 3     # top after reranking

# Load FAISS
embeddings = OpenAIEmbeddings()
vectorstore = FAISS.load_local(vectorstore_path, embeddings, allow_dangerous_deserialization=True)

# LLM
llm = OpenAI(temperature=0)

# Interactive loop
print("RAG FAQ Chatbot (type 'exit' to quit)")
while True:
    query = input("You: ").strip()
    if query.lower() in ["exit", "quit"]:
        print("Goodbye!")
        break

    # Retrieve + rerank
    candidate_docs = vectorstore.similarity_search(query, k=k_retrieve)
    top_docs = mmr_rerank(query, candidate_docs, embeddings, lambda_param=0.5, top_k=k_rerank)

    # Temporary retriever for top docs
    from langchain.schema import BaseRetriever, Document
    from typing import List

    class TopDocsRetriever(BaseRetriever):
        docs: List[Document]

        def _get_relevant_documents(self, query: str):
            return self.docs

    retriever = TopDocsRetriever(docs=top_docs)

    # QA Chain
    qa_chain = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)
    result = qa_chain.invoke(query)
    answer = result["result"] if isinstance(result, dict) else str(result)
    print("Bot:", answer)
