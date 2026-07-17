#!/usr/bin/env python3
"""
Ingest Obsidian vault into Qdrant with Gemma embeddings.
Skips unchanged files (by modified date) and cleans up deleted files.
Usage: python ingest.py /path/to/vault
"""

import os
import sys
import hashlib
import requests
from pathlib import Path
from datetime import datetime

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


def chunk_text(text: str, max_chars: int = 1000, overlap: int = 200) -> list[str]:
    """Split text into overlapping chunks."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + max_chars
        chunk = text[start:end]
        if chunk.strip():
            chunks.append(chunk.strip())
        start = end - overlap
    return chunks


def read_markdown(path: Path) -> dict | None:
    """Read a markdown file and extract metadata."""
    try:
        content = path.read_text(encoding="utf-8")
        if not content.strip():
            return None
        
        # Extract title from first heading or filename
        title = path.stem
        for line in content.split("\n"):
            if line.startswith("# "):
                title = line[2:].strip()
                break
        
        return {
            "path": str(path),
            "title": title,
            "content": content,
            "modified": datetime.fromtimestamp(path.stat().st_mtime).isoformat()
        }
    except Exception as e:
        print(f"Error reading {path}: {e}")
        return None


def init_collection():
    """Initialize Qdrant collection."""
    # Check if collection exists
    resp = requests.get(f"{QDRANT_URL}/collections/{COLLECTION}")
    if resp.status_code == 200:
        print(f"Collection '{COLLECTION}' already exists")
        return
    
    # Create collection
    # Get embedding dimension
    test_emb = get_embedding("test")
    dim = len(test_emb)
    
    resp = requests.put(
        f"{QDRANT_URL}/collections/{COLLECTION}",
        json={
            "vectors": {
                "size": dim,
                "distance": "Cosine"
            }
        }
    )
    resp.raise_for_status()
    print(f"Created collection '{COLLECTION}' with dimension {dim}")


def get_existing_index() -> dict[str, dict]:
    """Fetch all existing points from Qdrant, grouped by file path.
    
    Returns: {path: {point_ids: [id, ...], modified: str}}
    """
    existing = {}
    offset = None
    
    while True:
        body = {"limit": 100, "with_payload": ["path", "modified"], "with_vector": False}
        if offset:
            body["offset"] = offset
        
        resp = requests.post(
            f"{QDRANT_URL}/collections/{COLLECTION}/points/scroll",
            json=body
        )
        resp.raise_for_status()
        result = resp.json()["result"]
        
        for point in result["points"]:
            path = point["payload"]["path"]
            if path not in existing:
                existing[path] = {"point_ids": [], "modified": None}
            existing[path]["point_ids"].append(point["id"])
            existing[path]["modified"] = point["payload"]["modified"]
        
        offset = result.get("next_page_offset")
        if not offset:
            break
    
    return existing


def delete_points(point_ids: list[str]):
    """Delete points from Qdrant by IDs."""
    if not point_ids:
        return
    resp = requests.post(
        f"{QDRANT_URL}/collections/{COLLECTION}/points/delete",
        json={"points": point_ids}
    )
    resp.raise_for_status()
    print(f"  Deleted {len(point_ids)} orphaned points")


def ingest_vault(vault_path: str):
    """Ingest all markdown files from vault, skipping unchanged files."""
    vault = Path(vault_path)
    if not vault.exists():
        print(f"Vault not found: {vault_path}")
        sys.exit(1)
    
    md_files = list(vault.rglob("*.md"))
    print(f"Found {len(md_files)} markdown files in vault")
    
    init_collection()
    
    # Build index of what's already in Qdrant
    existing = get_existing_index()
    print(f"Found {len(existing)} files already indexed in Qdrant")
    
    # Track which vault paths we've seen (for cleanup)
    seen_paths = set()
    skipped = 0
    updated = 0
    new = 0
    
    points = []
    for i, md_file in enumerate(md_files):
        doc = read_markdown(md_file)
        if not doc:
            continue
        
        seen_paths.add(doc["path"])
        
        # Check if file is unchanged
        if doc["path"] in existing:
            qdrant_modified = existing[doc["path"]]["modified"]
            if qdrant_modified == doc["modified"]:
                skipped += 1
                continue
            else:
                # File changed — delete old points before re-ingesting
                print(f"[{i+1}/{len(md_files)}] {md_file.name} (modified, re-indexing)")
                delete_points(existing[doc["path"]]["point_ids"])
                updated += 1
        else:
            print(f"[{i+1}/{len(md_files)}] {md_file.name} (new)")
            new += 1
        
        chunks = chunk_text(doc["content"])
        print(f"  → {len(chunks)} chunks")
        
        for j, chunk in enumerate(chunks):
            try:
                embedding = get_embedding(chunk)
                point_id = hashlib.md5(f"{doc['path']}:{j}".encode()).hexdigest()
                
                points.append({
                    "id": point_id,
                    "vector": embedding,
                    "payload": {
                        "text": chunk,
                        "path": doc["path"],
                        "title": doc["title"],
                        "chunk_index": j,
                        "modified": doc["modified"]
                    }
                })
                
                # Batch upsert every 100 points
                if len(points) >= 100:
                    upsert_batch(points)
                    points = []
                    
            except Exception as e:
                print(f"  Error embedding chunk {j}: {e}")
    
    # Upsert remaining
    if points:
        upsert_batch(points)
    
    # Cleanup: remove points for files that no longer exist
    orphaned_paths = set(existing.keys()) - seen_paths
    if orphaned_paths:
        print(f"\nCleaning up {len(orphaned_paths)} deleted files...")
        for path in orphaned_paths:
            print(f"  Removing {Path(path).name}")
            delete_points(existing[path]["point_ids"])
    else:
        print("\nNo orphaned files found.")
    
    # Summary
    print(f"\n{'='*40}")
    print(f"Summary:")
    print(f"  Skipped (unchanged): {skipped}")
    print(f"  Updated (modified):  {updated}")
    print(f"  New files:           {new}")
    print(f"  Orphaned removed:    {len(orphaned_paths)}")
    print(f"{'='*40}")
    print("Ingestion complete!")


def upsert_batch(points: list):
    """Upsert a batch of points to Qdrant."""
    resp = requests.put(
        f"{QDRANT_URL}/collections/{COLLECTION}/points",
        json={"points": points}
    )
    resp.raise_for_status()
    print(f"  Upserted {len(points)} points")


if __name__ == "__main__":
    vault_path = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/Obsidian/Brain")
    ingest_vault(vault_path)
