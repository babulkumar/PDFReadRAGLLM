"""
llm.py — LLM factory and RAG chain construction.

Uses pure LCEL (langchain_core only) — no deprecated langchain.chains imports.
The LLM is created once as a module-level singleton to prevent the
'client has been closed' error that occurs when ChatAnthropic's HTTP
client is garbage-collected between calls.
"""

import os
from typing import Iterator, List

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import (
    RunnablePassthrough,
    RunnableParallel,
    RunnableLambda,
)
from langchain_core.messages import BaseMessage

import config


# ── LLM singleton ─────────────────────────────────────────────────────────────
# Created once at first call and reused for every chain invocation.
# This keeps the underlying HTTP client alive for the lifetime of the process.

_llm_instance = None


def get_llm():
    """Return the shared LLM instance, creating it on first call."""
    global _llm_instance
    if _llm_instance is not None:
        return _llm_instance


    provider = config.LLM_PROVIDER

    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise EnvironmentError("ANTHROPIC_API_KEY environment variable is not set.")

        _llm_instance = ChatAnthropic(
            model=config.ANTHROPIC_MODEL,
            api_key=api_key,
            timeout=60,
            max_retries=2,
        )
        print(f"[llm] Anthropic · model='{config.ANTHROPIC_MODEL}'")

    elif provider == "openai":
        from langchain_openai import ChatOpenAI

        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise EnvironmentError("OPENAI_API_KEY environment variable is not set.")

        _llm_instance = ChatOpenAI(
            model=config.OPENAI_MODEL,
            api_key=api_key,
        )
        print(f"[llm] OpenAI · model='{config.OPENAI_MODEL}'")

    else:
        raise ValueError(
            f"Unknown LLM_PROVIDER '{provider}'. Choose 'anthropic' or 'openai'."
        )

    return _llm_instance


# ── Helpers ───────────────────────────────────────────────────────────────────

def _format_docs(docs) -> str:
    """Format retrieved documents into a numbered context block."""
    return "\n\n".join(
        f"[Page {d.metadata.get('page', '?')}] {d.page_content}"
        for d in docs
    )


# ── RAG chains (pure LCEL) ────────────────────────────────────────────────────

def build_rag_chain(retriever):
    """
    Simple one-shot RAG chain (no chat history).
    Input : a question string
    Output: answer string
    """
    llm = get_llm()

    prompt = ChatPromptTemplate.from_messages([
        ("system", config.SYSTEM_PROMPT),
        ("human", "Context:\n{context}\n\nQuestion: {question}"),
    ])

    chain = (
        {"context": retriever | _format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain


def build_rag_chain_with_sources(retriever):
    """
    RAG chain that also returns the source passages used.
    Input : a question string
    Output: {"answer": str, "sources": str}
    """
    rag_chain = build_rag_chain(retriever)

    chain_with_sources = RunnableParallel(
        answer=rag_chain,
        sources=(retriever | _format_docs),
    )
    return chain_with_sources


def build_conversational_chain(retriever):
    """
    Conversational RAG chain — pure LCEL, no langchain.chains dependency.
    Input : {"question": str, "chat_history": List[BaseMessage]}
    Output: {"answer": str, "context": str}

    Step 1 — condense : rephrase follow-up using chat history into a
                         self-contained question for the retriever.
    Step 2 — retrieve : fetch top-k chunks from the vector store.
    Step 3 — answer   : generate a grounded answer with full history.
    """
    llm = get_llm()

    # ── Step 1: condense ──────────────────────────────────────────────────────
    condense_prompt = ChatPromptTemplate.from_messages([
        ("system",
         "Given the conversation history and the latest user question, "
         "rewrite the question as a fully self-contained standalone question. "
         "Do NOT answer it — only rephrase if needed, otherwise return it as-is."),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}"),
    ])

    def condense_question(x: dict) -> dict:
        """Rephrase only when chat history exists; pass through on first turn."""
        if x.get("chat_history"):
            rephrased = (condense_prompt | llm | StrOutputParser()).invoke(x)
            return {**x, "question": rephrased}
        return x

    # ── Step 2: retrieve ──────────────────────────────────────────────────────
    def retrieve_context(x: dict) -> dict:
        docs = retriever.invoke(x["question"])
        return {**x, "context": _format_docs(docs)}

    # ── Step 3: answer ────────────────────────────────────────────────────────
    answer_prompt = ChatPromptTemplate.from_messages([
        ("system", config.SYSTEM_PROMPT + "\n\nContext:\n{context}"),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}"),
    ])

    def generate_answer(x: dict) -> dict:
        answer = (answer_prompt | llm | StrOutputParser()).invoke(x)
        return {"answer": answer, "context": x["context"]}

    # ── Compose ───────────────────────────────────────────────────────────────
    full_chain = (
        RunnableLambda(condense_question)
        | RunnableLambda(retrieve_context)
        | RunnableLambda(generate_answer)
    )

    return full_chain


# ── Streaming helper ──────────────────────────────────────────────────────────

def stream_answer(chain, question: str) -> Iterator[str]:
    """Stream tokens from a simple (non-conversational) RAG chain."""
    for chunk in chain.stream(question):
        yield chunk