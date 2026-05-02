import os
from tqdm.auto import tqdm
from langchain.embeddings.openai import OpenAIEmbeddings
from langchain.docstore.document import Document
from langchain_pinecone import PineconeVectorStore

from ingestion.pdf_loader import read_pdf
from ingestion.chunker import split_text, extract_document_name


def ingest_documents(
    documents_dir: str,
    index_name: str,
    batch_size: int = 32,
):
    """
    Reads all PDFs in documents_dir, chunks them, embeds each chunk,
    and upserts into the Pinecone index with metadata.
    """
    embeddings = OpenAIEmbeddings(
        model="text-embedding-ada-002",
        show_progress_bar=True,
    )
    vectorstore = PineconeVectorStore(index_name=index_name, embedding=embeddings)
    embed_client = OpenAIEmbeddings(model="text-embedding-ada-002")

    pdf_files = [f for f in os.listdir(documents_dir) if f.endswith(".pdf")]
    if not pdf_files:
        print("No PDF files found in", documents_dir)
        return

    for file_name in pdf_files:
        file_path = os.path.join(documents_dir, file_name)
        print(f"\nProcessing: {file_name}")

        raw_text   = read_pdf(file_path)
        doc_name   = extract_document_name(raw_text)
        chunks     = split_text(raw_text)

        print(f"  Document name detected: {doc_name}")
        print(f"  Total chunks: {len(chunks)}")

        for i in tqdm(range(0, len(chunks), batch_size), desc="  Uploading"):
            batch       = chunks[i : i + batch_size]
            chunk_ids   = [f"{file_name}_chunk_{j}" for j in range(i, i + len(batch))]

            documents = [
                Document(
                    page_content=f"Text: {text}",
                    metadata={
                        "text":        text,
                        "document_id": file_name,
                        "chunk_id":    chunk_id,
                        "name":        doc_name,
                    },
                )
                for text, chunk_id in zip(batch, chunk_ids)
            ]

            vectorstore.add_documents(documents)

    print("\nIngestion complete.")