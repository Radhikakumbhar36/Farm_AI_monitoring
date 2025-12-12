"""RAG indexer: chunk documents, embed, and store into vector index.

Supports two backends:
 - pgvector (Postgres with pgvector extension)
 - faiss (local FAISS index for small deployments)

This is a lightweight, production-oriented indexer with metadata tagging.
"""
from typing import List, Dict, Optional
import os
import math
import json
from pathlib import Path

try:
    # sentence-transformers for embeddings
    from sentence_transformers import SentenceTransformer
except Exception:
    SentenceTransformer = None

import numpy as np

EMBED_MODEL = os.getenv("EMBED_MODEL", "all-MiniLM-L6-v2")


def load_embedder():
    if SentenceTransformer is None:
        raise RuntimeError("sentence-transformers not installed")
    return SentenceTransformer(EMBED_MODEL)


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> List[str]:
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk = words[i : i + chunk_size]
        chunks.append(" ".join(chunk))
        i += chunk_size - overlap
    return chunks


def index_documents_pgvector(conn, docs: List[Dict], embedder=None, table_name: str = "rag_embeddings"):
    """Index documents into Postgres+pgvector table.

    docs: list of {"id": str, "text": str, "meta": {...}}
    conn: SQLAlchemy connection or psycopg connection supporting execute
    """
    if embedder is None:
        embedder = load_embedder()

    # Ensure table exists (simple schema)
    create_sql = f"""
    CREATE TABLE IF NOT EXISTS {table_name} (
        id TEXT PRIMARY KEY,
        content TEXT,
        embedding vector,
        metadata JSONB
    );
    """
    conn.execute(create_sql)

    for d in docs:
        chunks = chunk_text(d.get("text", ""))
        for idx, chunk in enumerate(chunks):
            chunk_id = f"{d['id']}_{idx}"
            emb = embedder.encode(chunk).astype("float32")
            # Upsert record
            upsert_sql = f"INSERT INTO {table_name} (id, content, embedding, metadata) VALUES (%s, %s, %s, %s) ON CONFLICT (id) DO UPDATE SET content = EXCLUDED.content, embedding = EXCLUDED.embedding, metadata = EXCLUDED.metadata"
            conn.execute(upsert_sql, (chunk_id, chunk, emb.tobytes(), json.dumps(d.get("meta", {}))))


def index_documents_faiss(index_path: str, docs: List[Dict], embedder=None, dim: Optional[int] = None):
    """Build a FAISS index locally and write metadata files. Suitable for small deployments.
    """
    try:
        import faiss
    except Exception:
        raise RuntimeError("faiss-cpu not installed")

    if embedder is None:
        embedder = load_embedder()

    embeddings = []
    metadatas = []
    ids = []
    for d in docs:
        chunks = chunk_text(d.get("text", ""))
        for idx, chunk in enumerate(chunks):
            chunk_id = f"{d['id']}_{idx}"
            emb = embedder.encode(chunk).astype("float32")
            embeddings.append(emb)
            metadatas.append({"content": chunk, "meta": d.get("meta", {})})
            ids.append(chunk_id)

    if len(embeddings) == 0:
        return

    dim = dim or len(embeddings[0])
    xb = np.stack(embeddings)
    index = faiss.IndexFlatL2(dim)
    index.add(xb)
    Path(index_path).parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, index_path)
    # store metadatas and ids
    with open(index_path + ".meta.json", "w", encoding="utf-8") as f:
        json.dump({"ids": ids, "metadatas": metadatas}, f)


if __name__ == "__main__":
    print("RAG indexer module. Use index_documents_pgvector or index_documents_faiss from scripts.")
def build_index(docs):
    # placeholder indexer
    return True
