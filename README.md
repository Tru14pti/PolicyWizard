# Policy Chatbot

A RAG-based chatbot for querying company HR policies.
Built with LangChain, Pinecone, OpenAI, and MongoDB.

## Architecture

PDF documents → chunker → OpenAI embeddings → Pinecone (vector DB)
↓
User question → similarity retriever → contextual compressor → LLM → answer
↑
MongoDB (session history)

## Setup

1. Clone the repo
2. Install dependencies:
```bash
   pip install -r requirements.txt
   python -m spacy download en_core_web_sm
```
3. Copy `.env.example` to `.env` and fill in your API keys:
```bash
   cp .env.example .env
```
4. Place your PDF policy documents in `./documents/`

## Ingestion (run once or when PDFs change)

```bash
python run_ingestion.py
```

## Running the chatbot

```bash
python run_chatbot.py <session_id> <model_name> "<question>"

# Example
python run_chatbot.py user_123 gpt-4o "How many casual leaves do I get per year?"
```