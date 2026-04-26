from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, OpenAI
from langchain.chains import RetrievalQA
from dotenv import load_dotenv
import os

load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise ValueError("OPENAI_API_KEY is not set. Add it to your .env file.")

# Load FAISS
embeddings = OpenAIEmbeddings()
vectorstore = FAISS.load_local("../faiss_index", embeddings, allow_dangerous_deserialization=True)

# Create retriever (fetch more for reranking)
retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

# LLM
llm = OpenAI(temperature=0)

# QA chain
qa_chain = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)

# Test query
query = "How do I reset my password?"
answer = qa_chain.invoke(query)
print("Answer:", answer)
