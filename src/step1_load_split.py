from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter

# 1. Load FAQ text files
files = [
    "../faqs_account_payment.txt",
    "../faqs_shipping_returns.txt",
    "../faqs_general_extras.txt"
]
documents=[]
for file in files:
    loader = TextLoader(file, encoding="utf-8")
    documents.extend(loader.load())
print(f"Loaded {len(documents)} document(s)")

# 2. Split into chunks
text_splitter = CharacterTextSplitter(
    separator="\n",
    chunk_size=500,
    chunk_overlap=50,
    length_function=len
)
docs = text_splitter.split_documents(documents)
print(f"Split into {len(docs)} chunks")

# 3. Add metadata (id + source)
for idx, doc in enumerate(docs):
    doc.metadata["id"] = f"doc_{idx+1}"
    doc.metadata["source"] = doc.metadata.get("source", "unknown")
    print(f"doc {idx+1} metadata:", doc.metadata)

# 4. Preview first 3 chunks
for i, doc in enumerate(docs[:3]):
    print(f"\nChunk {i+1} ID: {doc.metadata['id']}")
    print(f"Source: {doc.metadata['source']}")
    print(doc.page_content[:200], "...")
