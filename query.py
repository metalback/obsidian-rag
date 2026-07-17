#!/usr/bin/env python3
"""
Query Obsidian vault via Qdrant + Gemma embeddings.
Usage: python query.py "your search query"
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

def search(query: str, limit: int = 5) -> list[dict]:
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
    
    results = resp.json()["result"]
    return results

def format_results(results: list[dict]) -> str:
    """Format search results for display."""
    output = []
    for i, r in enumerate(results, 1):
        payload = r["payload"]
        score = r["score"]
        output.append(f"--- Result {i} (score: {score:.4f}) ---")
        output.append(f"Title: {payload['title']}")
        output.append(f"Path: {payload['path']}")
        output.append(f"Content:\n{payload['text']}")
        output.append("")
    return "\n".join(output)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python query.py 'your search query'")
        sys.exit(1)
    
    query = " ".join(sys.argv[1:])
    results = search(query)
    print(format_results(results))
