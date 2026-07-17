"""
main.py — Orchestrator and CLI entry point.

Usage:
    python main.py ingest document.pdf
    python main.py query
    python main.py ask "What are the key findings?"
    python main.py chat          # conversational mode with history
"""
import os


os.environ["CURL_CA_BUNDLE"]     = r"C:\Users\babul.jha\Documents\AIAgentProjects\zscaler.cer"
os.environ["REQUESTS_CA_BUNDLE"] = r"C:\Users\babul.jha\Documents\AIAgentProjects\zscaler.cer"
os.environ["HF_HUB_DISABLE_SSL"] = "1"


from dotenv import load_dotenv
load_dotenv()  # loads .env into os.environ before anything else

import argparse
import sys
from pathlib import Path

from langchain_core.messages import HumanMessage, AIMessage

import loader
import embeddings as emb_module
import vectorstore as vs_module
import llm as llm_module


# ── Pipeline steps ────────────────────────────────────────────────────────────

def ingest(pdf_path: str) -> None:
    """Load a PDF, chunk it, embed it, and persist to the vector store."""
    print(f"\n{'='*50}")
    print(f" INGESTING: {pdf_path}")
    print(f"{'='*50}")

    chunks     = loader.load_and_chunk(pdf_path)
    embeddings = emb_module.get_embeddings()
    vs_module.build_vectorstore(chunks, embeddings)

    print(f"\n✓ Ingestion complete — {len(chunks)} chunks stored.\n")


def get_retriever():
    """Load a persisted vector store and return its retriever."""
    embeddings = emb_module.get_embeddings()
    vs         = vs_module.load_vectorstore(embeddings)
    return vs_module.get_retriever(vs)


# ── Query modes ───────────────────────────────────────────────────────────────

def ask_once(question: str) -> None:
    """Answer a single question and print the result."""
    retriever = get_retriever()
    chain     = llm_module.build_rag_chain_with_sources(retriever)
    result    = chain.invoke(question)

    print("\n── Answer ───────────────────────────────────────────────────")
    print(result["answer"])
    print("\n── Sources used ─────────────────────────────────────────────")
    print(result["sources"])


def query_loop() -> None:
    """Interactive Q&A loop (stateless — no chat history)."""
    retriever = get_retriever()
    chain     = llm_module.build_rag_chain(retriever)

    print("\nRAG Query Mode  |  type 'quit' to exit\n")
    while True:
        try:
            question = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            break

        if not question:
            continue
        if question.lower() in {"quit", "exit", "q"}:
            break

        print("\nClaude: ", end="", flush=True)
        for chunk in llm_module.stream_answer(chain, question):
            print(chunk, end="", flush=True)
        print("\n")


def chat_loop() -> None:
    """Conversational loop with full chat history (follow-up questions work)."""
    retriever   = get_retriever()
    chain       = llm_module.build_conversational_chain(retriever)
    chat_history = []

    print("\nConversational RAG Mode  |  type 'quit' to exit\n")
    while True:
        try:
            question = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            break

        if not question:
            continue
        if question.lower() in {"quit", "exit", "q"}:
            break

        result = chain.invoke({"question": question, "chat_history": chat_history})
        answer = result["answer"]

        print(f"\nClaude: {answer}\n")

        # Accumulate history for next turn
        chat_history.extend([
            HumanMessage(content=question),
            AIMessage(content=answer),
        ])


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Modular RAG pipeline — ingest PDFs and query with Claude."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # ingest
    p_ingest = sub.add_parser("ingest", help="Ingest one or more PDFs")
    p_ingest.add_argument("pdfs", nargs="+", help="PDF file path(s)")

    # ask (single question)
    p_ask = sub.add_parser("ask", help="Ask a single question")
    p_ask.add_argument("question", help="Your question")

    # query (interactive, stateless)
    sub.add_parser("query", help="Interactive Q&A (no history)")

    # chat (interactive, with history)
    sub.add_parser("chat", help="Conversational Q&A (with history)")

    args = parser.parse_args()

    if args.command == "ingest":
        for pdf in args.pdfs:
            ingest(pdf)

    elif args.command == "ask":
        ask_once(args.question)

    elif args.command == "query":
        query_loop()

    elif args.command == "chat":
        chat_loop()


if __name__ == "__main__":
    main()