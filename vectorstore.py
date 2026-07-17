"""
vectorstore.py — Vector store creation, persistence, and retrieval.
"""

from typing import List
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStore

import config


# ── Build ─────────────────────────────────────────────────────────────────────

def build_vectorstore(chunks: List[Document], embeddings: Embeddings) -> VectorStore:
    """
    Embed chunks and store them in the configured vector store.
    Persists to disk automatically (Chroma) or via .save_local() (FAISS).
    """
    store = config.VECTOR_STORE

    if store == "chroma":
        from langchain_chroma import Chroma

        vs = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=config.CHROMA_DIR,
            collection_name=config.COLLECTION_NAME,
        )
        print(f"[vectorstore] Chroma · {len(chunks)} chunks stored → '{config.CHROMA_DIR}'")
        return vs

    elif store == "faiss":
        from langchain_community.vectorstores import FAISS

        vs = FAISS.from_documents(chunks, embeddings)
        vs.save_local(config.FAISS_INDEX_DIR)
        print(f"[vectorstore] FAISS · {len(chunks)} chunks stored → '{config.FAISS_INDEX_DIR}'")
        return vs

    else:
        raise ValueError(f"Unknown VECTOR_STORE '{store}'. Choose 'chroma' or 'faiss'.")


# ── Load persisted ────────────────────────────────────────────────────────────

def load_vectorstore(embeddings: Embeddings) -> VectorStore:
    """Load a previously persisted vector store from disk."""
    store = config.VECTOR_STORE

    if store == "chroma":
        from langchain_chroma import Chroma

        vs = Chroma(
            persist_directory=config.CHROMA_DIR,
            embedding_function=embeddings,
            collection_name=config.COLLECTION_NAME,
        )
        print(f"[vectorstore] Chroma loaded from '{config.CHROMA_DIR}'")
        return vs

    elif store == "faiss":
        from langchain_community.vectorstores import FAISS

        vs = FAISS.load_local(
            config.FAISS_INDEX_DIR,
            embeddings,
            allow_dangerous_deserialization=True,
        )
        print(f"[vectorstore] FAISS loaded from '{config.FAISS_INDEX_DIR}'")
        return vs

    else:
        raise ValueError(f"Unknown VECTOR_STORE '{store}'.")


# ── Retriever ─────────────────────────────────────────────────────────────────

def get_retriever(vs: VectorStore):
    """Return a LangChain retriever from the vector store using config settings."""
    search_kwargs = {"k": config.TOP_K}
    if config.SEARCH_TYPE == "mmr":
        search_kwargs["fetch_k"] = config.MMR_FETCH_K

    retriever = vs.as_retriever(
        search_type=config.SEARCH_TYPE,
        search_kwargs=search_kwargs,
    )
    print(f"[vectorstore] Retriever · type={config.SEARCH_TYPE}, k={config.TOP_K}")
    return retriever