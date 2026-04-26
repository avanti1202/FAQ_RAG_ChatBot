from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from dotenv import load_dotenv
import os

load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise ValueError("OPENAI_API_KEY is not set. Add it to your .env file.")

# Load & chunk documents
files = [
    "../faqs_account_payment.txt",
    "../faqs_shipping_returns.txt",
    "../faqs_general_extras.txt"
]
documents=[]
for file in files:
    loader = TextLoader(file, encoding="utf-8")
    documents.extend(loader.load())
text_splitter = CharacterTextSplitter(separator="\n", chunk_size=500, chunk_overlap=50)
docs = text_splitter.split_documents(documents)
for idx, doc in enumerate(docs):
    doc.metadata["id"] = f"doc_{idx+1}"

# Create embeddings & FAISS index
embeddings = OpenAIEmbeddings()
vectorstore = FAISS.from_documents(docs, embeddings)
vectorstore.save_local("../faiss_index")
print("Embeddings saved in FAISS successfully!")
