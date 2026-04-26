# 📘 RAG FAQ Chatbot

A Retrieval-Augmented Generation (RAG) chatbot built using **LangChain**, **FAISS**, and **OpenAI embeddings**.  
It answers questions based on a FAQ dataset, combining vector search with LLM-powered responses.

---

## 🎯 Problem Statement

E-commerce platforms often have long FAQ sections covering account issues, payments, shipping, returns, and general queries.  
Users typically find it hard to search these FAQs manually.

This project implements a FAQ chatbot that uses Retrieval-Augmented Generation (RAG) to:  
- Retrieve relevant FAQ entries using semantic search (FAISS + embeddings).  
- Generate natural, conversational answers using OpenAI’s GPT models.  

---

## 📝 Project Overview

This project demonstrates how to implement a RAG-based chatbot that:  
- Loads and splits FAQ documents into manageable chunks.  
- Creates embeddings using OpenAI models.  
- Stores and queries embeddings efficiently using FAISS.  
- Retrieves and ranks relevant information to answer user queries accurately.  

---

## ⚙️ Tech Stack
- Python 3.10+  
- LangChain  
- FAISS  
- OpenAI Embeddings & GPT-3.5/4 (via OpenAI API)  

---

## ✨ Features
- Load FAQs and split into chunks for better retrieval.  
- Generate embeddings for each chunk using OpenAI models.  
- Store embeddings in FAISS for fast similarity search.  
- Retrieve top relevant chunks for a given query.  
- Apply **MMR reranking** to ensure diversity of results.  
- Answer queries via a RetrievalQA chain.  
- Interactive chatbot interface in **terminal (CLI)**.  

---

## 🚀 Setup Instructions

### 1. Clone the repository
```bash
git clone https://github.com/Omkar10010/rag_faq_chatbot
cd rag_faq_chatbot
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Set OpenAI API Key
Create a `.env` file in the project root and add:  
```env
OPENAI_API_KEY="your_openai_api_key_here"
```

---

## ▶️ Running the Project

### Option 1: Run via `main.py` (recommended)
Minimal pipeline (Steps 1 → 2 → 6):  
```bash
python src/main.py
```
This runs: load/split, embed/index, and launches the chatbot.

---

### Option 2: Run step by step
Run each script individually:  

```bash
# Step 1: Load and split FAQ
python src/step1_load_split.py

# Step 2: Create embeddings & FAISS index
python src/step2_embeddings_faiss.py

# Step 3: Test retriever (optional)
python src/step3_retriever.py

# Step 4: Reranking demo (optional)
python src/step4_rerank.py

# Step 5: Evaluation metrics (optional)
python src/step5_evaluation.py

# Step 6: Start chatbot
python src/step6_chatbot.py
```

---

## 💡 Example Queries
```text
You: How do I reset my password?
Bot: On the login page, click 'Forgot Password' and follow the instructions sent to your registered email address.

You: How can I track my order?
Bot: Log in to your account, go to 'My Orders', and click 'Track Order' for the latest status.

You: Do you ship internationally?
Bot: Yes, we ship to over 50 countries worldwide. Shipping costs vary based on location.
```

---

## 📜 License
MIT License – free to use and modify.  
