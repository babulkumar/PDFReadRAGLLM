"""
embeddings.py — Embedding model factory.
"""

import os
import ssl

# ── SSL fix (must happen before ANY huggingface/requests imports) ─────────────
# Disables SSL verification globally for huggingface_hub, requests, and httpx.
# Required on Mac (missing system certs) and corporate networks (MITM proxies).

os.environ["CURL_CA_BUNDLE"]          = r"C:\Users\babul.jha\Documents\AIAgentProjects\zscaler.cer"
os.environ["REQUESTS_CA_BUNDLE"]      = r"C:\Users\babul.jha\Documents\AIAgentProjects\zscaler.cer"
os.environ["SSL_CERT_FILE"]           = r"C:\Users\babul.jha\Documents\AIAgentProjects\zscaler.cer"
os.environ["HF_HUB_DISABLE_SSL"]      = "1"      # huggingface_hub >= 0.16
os.environ["HUGGINGFACE_HUB_VERBOSITY"] = "error"

# Patch Python's default SSL context to skip verification
ssl._create_default_https_context = ssl._create_unverified_context

# Patch requests session if already imported
try:
    import requests
    requests.Session.verify = False
    import urllib3
    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
except Exception:
    pass

# Patch httpx if present (used by newer huggingface_hub)
try:
    import httpx
    _original_init = httpx.Client.__init__
    def _patched_init(self, *args, **kwargs):
        kwargs["verify"] = False
        _original_init(self, *args, **kwargs)
    httpx.Client.__init__ = _patched_init

    _original_async_init = httpx.AsyncClient.__init__
    def _patched_async_init(self, *args, **kwargs):
        kwargs["verify"] = False
        _original_async_init(self, *args, **kwargs)
    httpx.AsyncClient.__init__ = _patched_async_init
except Exception:
    pass

from langchain_core.embeddings import Embeddings
import config


def get_embeddings() -> Embeddings:
    """
    Return an embedding model based on config.EMBEDDING_PROVIDER.

    Supported providers:
        "huggingface"  — local, free, no API key needed
        "openai"       — cloud, requires OPENAI_API_KEY env var
    """
    provider = config.EMBEDDING_PROVIDER

    if provider == "huggingface":
        try:
            from langchain_huggingface import HuggingFaceEmbeddings
        except ImportError:
            from langchain_community.embeddings import HuggingFaceEmbeddings

        embeddings = HuggingFaceEmbeddings(
            model_name=config.HUGGINGFACE_MODEL,
            model_kwargs={"trust_remote_code": False},
        )
        print(f"[embeddings] HuggingFace · model='{config.HUGGINGFACE_MODEL}'")
        return embeddings

    elif provider == "openai":
        from langchain_openai import OpenAIEmbeddings

        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise EnvironmentError("OPENAI_API_KEY environment variable is not set.")

        embeddings = OpenAIEmbeddings(
            model=config.OPENAI_EMBED_MODEL,
            api_key=api_key,
        )
        print(f"[embeddings] OpenAI · model='{config.OPENAI_EMBED_MODEL}'")
        return embeddings

    else:
        raise ValueError(
            f"Unknown EMBEDDING_PROVIDER '{provider}'. Choose 'huggingface' or 'openai'."
        )