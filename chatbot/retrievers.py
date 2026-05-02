from langchain_pinecone import PineconeVectorStore
from langchain.embeddings.openai import OpenAIEmbeddings
from langchain.chat_models import ChatOpenAI
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import LLMChainFilter


def build_retrievers(cfg: dict):
    """
    Returns a contextual compression retriever that wraps a similarity
    search retriever. The compressor filters out irrelevant documents
    using a lightweight LLM pass before they reach the main chain.
    """
    embeddings  = OpenAIEmbeddings()
    vectorstore = PineconeVectorStore(
        index_name=cfg["pinecone_index_name"],
        embedding=embeddings,
    )

    similarity_retriever = vectorstore.as_retriever(
        search_type="similarity_score_threshold",
        search_kwargs={
            "score_threshold": 0.7,
            "k": cfg["retrieved_documents"],
        },
    )

    compressor_llm = ChatOpenAI(
        model=cfg["contextual_model_name"],
        temperature=cfg["contextual_temperature"],
        streaming=True,
    )
    compressor = LLMChainFilter.from_llm(compressor_llm)

    return ContextualCompressionRetriever(
        base_compressor=compressor,
        base_retriever=similarity_retriever,
    )