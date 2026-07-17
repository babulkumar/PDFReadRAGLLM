# download_model.py
import os, ssl
os.environ["CURL_CA_BUNDLE"] = r"C:\Users\babul.jha\Documents\AIAgentProjects\zscaler.cer"
os.environ["REQUESTS_CA_BUNDLE"] = r"C:\Users\babul.jha\Documents\AIAgentProjects\zscaler.cer"
ssl._create_default_https_context = ssl._create_unverified_context

from sentence_transformers import SentenceTransformer

print("Downloading model...")
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
print(f"✓ Model saved to: {model._model_card_data}")

# Test it works
embedding = model.encode(["test sentence"])
print(f"✓ Embedding shape: {embedding.shape}")