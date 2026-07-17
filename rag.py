#!/usr/bin/env python3
"""
RAG query: search vault and generate context for Hermes.
Usage: python rag.py "your question"
"""

import sys
import requests
import json

# Config
OLLAMA_URL = "http://localhost:11434"
QDRANT_URL = "http://localhost:6333"
COLLECTION = "obsidian_vault"
EMBED_MODEL = "embeddinggemma:300m"

def get_embedding(text: str) -> list[float]:
    """Get embedding from Ollama."""
    resp = requests.post(
        f"{OLLAMA_URL}/api/embeddings",
        json={"model": EMBED_MODEL, "prompt": text}
    )
    resp.raise_for_status()
    return resp.json()["embedding"]

def search(query: str, limit: int = 3) -> list[dict]:
    """Search Qdrant for similar chunks."""
    embedding = get_embedding(query)
    
    resp = requests.post(
        f"{QDRANT_URL}/collections/{COLLECTION}/points/search",
        json={
            "vector": embedding,
            "limit": limit,
            "with_payload": True
        }
    )
    resp.raise_for_status()
    
    return resp.json()["result"]

def format_context(results: list[dict]) -> str:
    """Format search results as context for RAG."""
    context_parts = []
    for r in results:
        payload = r["payload"]
        context_parts.append(f"[{payload['title']}]\n{payload['text']}")
    return "\n\n".join(context_parts)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python rag.py 'your question'")
        sys.exit(1)
    
    query = " ".join(sys.argv[1:])
    results = search(query)
    context = format_context(results)
    
    print("=== CONTEXT FROM VAULT ===")
    print(context)
    print("==========================")
