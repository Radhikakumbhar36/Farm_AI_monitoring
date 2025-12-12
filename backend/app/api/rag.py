from fastapi import APIRouter
from pydantic import BaseModel
from typing import List, Dict, Any
import os
from pathlib import Path

router = APIRouter()


class QueryRequest(BaseModel):
    question: str
    top_k: int = 5


class DocHit(BaseModel):
    id: str
    score: float
    content: str
    meta: Dict[str, Any] = {}


def _load_text_docs():
    base = Path(__file__).resolve().parent.parent.parent / "ragr" / "prompts"
    docs = []
    if base.exists():
        for p in base.glob("**/*"):
            if p.is_file() and p.suffix in {".md", ".txt"}:
                docs.append({"id": str(p), "text": p.read_text(encoding="utf-8"), "meta": {"path": str(p)}})
    # also include README and docs
    docs_root = Path(__file__).resolve().parent.parent.parent / "docs"
    if docs_root.exists():
        for p in docs_root.glob("**/*"):
            if p.is_file() and p.suffix in {".md", ".txt"}:
                docs.append({"id": str(p), "text": p.read_text(encoding="utf-8"), "meta": {"path": str(p)}})
    return docs


@router.post("/query", response_model=List[DocHit])
def query_rag(req: QueryRequest):
    # Try vector-based retrieval if sentence-transformers + faiss available
    try:
        from sentence_transformers import SentenceTransformer
        import numpy as np
        try:
            import faiss
            use_faiss = True
        except Exception:
            use_faiss = False
    except Exception:
        SentenceTransformer = None
        use_faiss = False

    docs = _load_text_docs()

    # Fallback: TF-IDF
    if not SentenceTransformer or not docs:
        # Use sklearn TfidfVectorizer
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.metrics.pairwise import linear_kernel
        except Exception:
            # If sklearn missing, return docs content directly
            return [DocHit(id=d["id"], score=1.0, content=d["text"], meta=d.get("meta", {})) for d in docs[: req.top_k]]

        texts = [d["text"] for d in docs]
        vect = TfidfVectorizer(stop_words="english").fit_transform(texts + [req.question])
        q_vec = vect[-1]
        doc_vecs = vect[:-1]
        sims = linear_kernel(q_vec, doc_vecs).flatten()
        idxs = sims.argsort()[::-1][: req.top_k]
        hits = []
        for i in idxs:
            hits.append(DocHit(id=docs[i]["id"], score=float(sims[i]), content=docs[i]["text"], meta=docs[i].get("meta", {})))
        return hits

    # If sentence-transformers available, embed and use FAISS if present, otherwise brute-force cosine
    embedder = SentenceTransformer(os.getenv("EMBED_MODEL", "all-MiniLM-L6-v2"))
    q_emb = embedder.encode(req.question).astype("float32")

    if use_faiss:
        # try to find an index file
        idx_path = Path(__file__).resolve().parent.parent.parent / "ragr" / "index.faiss"
        meta_path = str(idx_path) + ".meta.json"
        if idx_path.exists() and Path(meta_path).exists():
            import faiss
            import json

            index = faiss.read_index(str(idx_path))
            D, I = index.search(np.array([q_emb]), req.top_k)
            meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
            hits = []
            for dist, idx in zip(D[0], I[0]):
                if idx < 0:
                    continue
                m = meta.get("metadatas", [])[idx]
                id_ = meta.get("ids", [])[idx]
                hits.append(DocHit(id=id_, score=float(dist), content=m.get("content", ""), meta=m.get("meta", {})))
            return hits

    # Brute force using embedding cosine similarity
    import numpy as np
    texts = [d["text"] for d in docs]
    embs = embedder.encode(texts).astype("float32")
    # normalize
    embs_norm = embs / np.linalg.norm(embs, axis=1, keepdims=True)
    qn = q_emb / np.linalg.norm(q_emb)
    sims = (embs_norm @ qn).flatten()
    idxs = sims.argsort()[::-1][: req.top_k]
    hits = []
    for i in idxs:
        hits.append(DocHit(id=docs[i]["id"], score=float(sims[i]), content=docs[i]["text"], meta=docs[i].get("meta", {})))
    return hits
