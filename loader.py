"""
loader.py — PDF loading and text chunking.
"""

from pathlib import Path
from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config


# ── Loader factory ────────────────────────────────────────────────────────────

def _get_loader(pdf_path: str):
    """Return the appropriate LangChain loader based on config.PDF_LOADER."""
    loaders = {
        "pypdf":        "langchain_community.document_loaders.PyPDFLoader",
        "pdfplumber":   "langchain_community.document_loaders.PDFPlumberLoader",
        "pymupdf":      "langchain_community.document_loaders.PyMuPDFLoader",
        "unstructured": "langchain_community.document_loaders.UnstructuredPDFLoader",
    }

    key = config.PDF_LOADER
    if key not in loaders:
        raise ValueError(f"Unknown PDF_LOADER '{key}'. Choose from: {list(loaders)}")

    module_path, class_name = loaders[key].rsplit(".", 1)
    import importlib
    module = importlib.import_module(module_path)
    loader_cls = getattr(module, class_name)
    return loader_cls(pdf_path)


# ── Public API ────────────────────────────────────────────────────────────────

def load_pdf(pdf_path: str) -> List[Document]:
    """Load a single PDF file and return a list of page-level Documents."""
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    loader = _get_loader(str(path))
    docs = loader.load()
    print(f"[loader] '{path.name}' → {len(docs)} pages loaded (loader: {config.PDF_LOADER})")
    return docs


def load_directory(dir_path: str) -> List[Document]:
    """Load all PDFs from a directory."""
    from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader

    loader = DirectoryLoader(
        dir_path,
        glob="**/*.pdf",
        loader_cls=PyPDFLoader,
        show_progress=True,
    )
    docs = loader.load()
    sources = set(d.metadata.get("source", "") for d in docs)
    print(f"[loader] {len(sources)} PDFs → {len(docs)} pages total")
    return docs


def split_documents(docs: List[Document]) -> List[Document]:
    """Split documents into overlapping chunks for embedding."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    print(f"[loader] {len(docs)} pages → {len(chunks)} chunks "
          f"(size={config.CHUNK_SIZE}, overlap={config.CHUNK_OVERLAP})")
    return chunks


def load_and_chunk(pdf_path: str) -> List[Document]:
    """Convenience: load a PDF and return ready-to-embed chunks."""
    docs = load_pdf(pdf_path)
    return split_documents(docs)