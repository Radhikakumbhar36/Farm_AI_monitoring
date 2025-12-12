"""Build a FAISS index from documents in ragr/prompts and docs directories.

Requires: sentence-transformers, faiss-cpu (or conda install)
Usage:
    python ./scripts/build_rag_index.py

Creates:
    ragr/index.faiss — FAISS index
    ragr/index.faiss.meta.json — metadata (ids, content, meta)
"""
import json
import sys
from pathlib import Path

# Ensure repo root is on sys.path
repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

try:
    from sentence_transformers import SentenceTransformer
except Exception as e:
    print(f"Error: sentence-transformers not installed: {e}")
    print("Install: pip install sentence-transformers")
    sys.exit(1)

try:
    import faiss
except Exception as e:
    print(f"Error: faiss not installed: {e}")
    print("Windows: conda install -c pytorch faiss-cpu")
    print("Linux/macOS: pip install faiss-cpu")
    sys.exit(1)

import numpy as np


def load_documents():
    docs = []
    # Load from ragr/prompts
    prompts_dir = repo_root / "ragr" / "prompts"
    if prompts_dir.exists():
        for p in prompts_dir.glob("**/*.md"):
            text = p.read_text(encoding="utf-8")
            docs.append({
                "id": f"prompts/{p.name}",
                "text": text,
                "path": str(p),
            })
    
    # Load from docs
    docs_dir = repo_root / "docs"
    if docs_dir.exists():
        for p in docs_dir.glob("**/*.md"):
            text = p.read_text(encoding="utf-8")
            docs.append({
                "id": f"docs/{p.name}",
                "text": text,
                "path": str(p),
            })
    
    # Load from README
    readme = repo_root / "README.md"
    if readme.exists():
        docs.append({
            "id": "README.md",
            "text": readme.read_text(encoding="utf-8"),
            "path": str(readme),
        })
    
    return docs


def build_index(output_dir="ragr"):
    docs = load_documents()
    if not docs:
        print("No documents found to index.")
        return
    
    print(f"Found {len(docs)} documents. Embedding...")
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = embedder.encode([d["text"] for d in docs]).astype("float32")
    
    # Build FAISS index
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)
    
    # Save index and metadata
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    index_file = output_path / "index.faiss"
    meta_file = output_path / "index.faiss.meta.json"
    
    faiss.write_index(index, str(index_file))
    
    meta = {
        "ids": [d["id"] for d in docs],
        "metadatas": [{"content": d["text"], "path": d["path"]} for d in docs],
    }
    meta_file.write_text(json.dumps(meta), encoding="utf-8")
    
    print(f"Index saved to {index_file}")
    print(f"Metadata saved to {meta_file}")


if __name__ == "__main__":
    build_index()
