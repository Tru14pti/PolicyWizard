"""
Entry point for PDF ingestion into Pinecone.

Usage:
    python run_ingestion.py

Reads all PDFs from the ./documents folder and pushes them to Pinecone.
API keys are loaded from environment variables or a .env file.
"""

import os
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

from dotenv import load_dotenv
load_dotenv()  # Loads .env if present

from ingestion.embedder import ingest_documents

DOCUMENTS_DIR = os.getenv("DOCUMENTS_DIR", "documents")
PINECONE_INDEX = os.getenv("PINECONE_INDEX_NAME", "policy")


def main():
    print(f"Starting ingestion from '{DOCUMENTS_DIR}' into index '{PINECONE_INDEX}'")
    ingest_documents(
        documents_dir=DOCUMENTS_DIR,
        index_name=PINECONE_INDEX,
    )


if __name__ == "__main__":
    main()