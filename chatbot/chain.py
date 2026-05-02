from langchain.chains.conversational_retrieval.base import ConversationalRetrievalChain
from langchain.chat_models import ChatOpenAI
from langchain.prompts import PromptTemplate
from langchain_core.runnables.history import RunnableWithMessageHistory

from chatbot.retrievers import build_retrievers
from chatbot.session import MongoDBChatMessageHistory

PROMPT_TEMPLATE = """system,
You are a policy wizard for Predikly Technologies — an assistant that helps
employees understand company policies.

1. Answer ONLY from the retrieved context below.
2. Analyze context and metadata carefully for aggregate questions.
3. The policy document covers:
   - Conflict of Interest Policy
   - Leave Policy (all leave types)
   - Rewards & Recognition Policy
   - Support Allowance Guidelines
   - Predikly Employee Handbook v1.4
   - Referral Policy
4. Saturday and Sunday are non-working days.
5. DO NOT answer if the information is not in the context.
6. Answer ONLY the question asked — no unsolicited extras.
7. Be brief and precise.
8. Double-check your answer for factual accuracy.

Question: {question}
Context:  {context}
"""


def build_chain(cfg: dict, model_name: str) -> RunnableWithMessageHistory:
    """
    Assembles the full RAG chain with MongoDB-backed session history.

    Args:
        cfg:        Config dict from config/loader.py
        model_name: OpenAI model name passed in at runtime (e.g. gpt-4o)

    Returns:
        A RunnableWithMessageHistory ready to invoke.
    """
    llm = ChatOpenAI(
        model=model_name,
        temperature=cfg["final_temperature"],
        streaming=True,
    )

    retriever = build_retrievers(cfg)

    prompt = PromptTemplate(
        template=PROMPT_TEMPLATE,
        input_variables=["context", "question"],
    )

    chain = ConversationalRetrievalChain.from_llm(
        llm,
        retriever=retriever,
        chain_type="stuff",
        get_chat_history=lambda h: h,
        combine_docs_chain_kwargs={"prompt": prompt},
    )

    def get_session_history(session_id: str) -> MongoDBChatMessageHistory:
        return MongoDBChatMessageHistory(
            connection_string=cfg["mongodb_connection_string"],
            session_id=session_id,
            context_limit=cfg["context_limit"],
            database_name=cfg["mongodb_database_name"],
            collection_name=cfg["mongodb_collection_name"],
        )

    return RunnableWithMessageHistory(
        chain,
        get_session_history,
        input_messages_key="question",
        history_messages_key="chat_history",
    )