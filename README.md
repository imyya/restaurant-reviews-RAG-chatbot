# Restaurant Reviews RAG Assistant

A question-answering chatbot that uses Retrieval-Augmented Generation (RAG) to answer questions about a pizza restaurant based on customer reviews.

## What it does

This project takes a dataset of restaurant reviews and lets you ask natural language questions about them. Instead of feeding the entire review dataset to the LLM (which would be slow and expensive), it uses vector similarity search to find the most relevant reviews for each question, then passes only those to the model for context.

For example, you could ask things like:
- "What do customers think about the pizza crust?"
- "Are there any complaints about wait times?"
- "How's the service?"

## How it works

1. Reviews are loaded from a CSV file and converted into embeddings using Ollama's `nomic-embed-text` model
2. These embeddings are stored in a local ChromaDB vector database
3. When you ask a question, it gets embedded and compared against the stored reviews
4. The 5 most similar reviews are retrieved and passed to TinyLlama along with your question
5. The model generates an answer based on the relevant reviews

## Requirements

- Python 3.8+
- Ollama installed and running locally
- The following Ollama models pulled:
  - `tinyllama:latest` (for generating responses)
  - `nomic-embed-text:latest` (for embeddings)

## Setup

1. Clone the repository

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Make sure Ollama is running and pull the required models:
```bash
ollama pull tinyllama
ollama pull nomic-embed-text
```

4. Run the assistant:
```bash
python main.py
```

The first run will take a bit longer as it builds the vector database from the reviews. After that, the database is persisted locally so subsequent runs are faster.

## Project Structure

- `main.py` - Main chat loop and LLM chain setup
- `vector.py` - Vector store initialization and document embedding logic
- `realistic_restaurant_reviews.csv` - The review dataset
- `chroma_langchain_db/` - Persisted vector database (created on first run)

## Notes

- The vector database is stored locally in `chroma_langchain_db/`. Delete this folder if you want to rebuild the embeddings from scratch.
- You can adjust the number of reviews retrieved by changing the `k` parameter in `vector.py`.
- Swap out `tinyllama` for a larger model if you want better quality responses (just update the model name in `main.py`).
