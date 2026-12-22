"""Hybrid retrieval: bge-small dense search in ChromaDB + BM25 keyword search, fused with RRF."""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from functools import lru_cache

from . import config

_STOP = set("""a an the of to in on for and or is are be by with at from as it this that what which who whom
how when where can i my me do does did will shall would should must have has had any all about there their
they them we you your if not no than then so such into under over per""".split())


# document vocabulary for common short forms students type
_ALIAS = {"sem": "semester", "sems": "semester", "exam": "examination", "exams": "examination",
          "cgpa": "cgpa", "sgpa": "sgpa", "hod": "head of department"}
_SUFFIXES = ("isation", "ization", "ations", "ation", "ised", "ized", "ising", "izing", "ings", "ing", "ed", "es", "s")


def _stem(t: str) -> str:
    """Light suffix stripping so 'hospitalised' and 'hospitalization' match in keyword search."""
    for suf in _SUFFIXES:
        if t.endswith(suf) and len(t) - len(suf) >= 4:
            return t[: -len(suf)]
    return t


def _tok(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9+%.]+", text.lower().replace("-", " "))
    words = " ".join(_ALIAS.get(w, w) for w in words).split()
    return [_stem(t) for t in words if t not in _STOP]


def correct_spelling(question: str, vocab: set[str]) -> str:
    """Fix misspelt words ('minimun atendance') using the document's own vocabulary.
    Only words of 4+ letters that are not in the document and have a very close match are changed."""
    import difflib

    def fix(m: re.Match) -> str:
        w = m.group(0)
        lw = w.lower()
        if len(lw) < 4 or lw in vocab or lw in _STOP or lw in _ALIAS:
            return w
        best = difflib.get_close_matches(lw, vocab, n=1, cutoff=0.85)
        return best[0] if best else w
    return re.sub(r"[A-Za-z]+", fix, question)


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.toks = [_tok(d) for d in docs]
        self.k1, self.b = k1, b
        self.avg = sum(map(len, self.toks)) / max(1, len(self.toks))
        df = Counter(t for d in self.toks for t in set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.tf = [Counter(d) for d in self.toks]

    def scores(self, query: str) -> list[float]:
        q = _tok(query)
        out = []
        for tf, d in zip(self.tf, self.toks):
            s = 0.0
            for t in q:
                if t in tf:
                    f = tf[t]
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * len(d) / self.avg))
            out.append(s)
        return out


def vector_backend() -> str:
    """'chroma' (full install) or 'numpy' (slim deploy: exported vectors + ONNX embedder)."""
    import os
    forced = os.getenv("VECTOR_BACKEND", "").lower()
    if forced in ("chroma", "numpy"):
        return forced
    try:
        import chromadb  # noqa: F401
        import sentence_transformers  # noqa: F401
        return "chroma" if (config.CHROMA_DIR / "chroma.sqlite3").exists() else "numpy"
    except ImportError:
        return "numpy"


class _NumpyCollection:
    """Minimal stand-in for a Chroma collection: cosine search over vectors exported from the index."""
    def __init__(self, chunks):
        import numpy as np
        self.np = np
        self.ids = [c["id"] for c in chunks]
        self.vecs = np.load(config.CHROMA_DIR / "vectors_onnx.npy")

    def query(self, query_embeddings, n_results):
        sims = self.vecs @ self.np.asarray(query_embeddings[0], dtype=self.np.float32)
        top = self.np.argsort(-sims)[:n_results]
        return {"ids": [[self.ids[i] for i in top]], "distances": [[float(1 - sims[i]) for i in top]]}


@lru_cache(maxsize=1)
def _store():
    chunks = json.loads((config.CHROMA_DIR / "chunks.json").read_text(encoding="utf-8"))
    if vector_backend() == "chroma":
        import chromadb
        col = chromadb.PersistentClient(path=str(config.CHROMA_DIR)).get_collection(config.COLLECTION)
        from .embeddings import embed_query as eq
    else:
        col = _NumpyCollection(chunks)
        from .onnx_embed import embed_query as eq
    vocab = {w for c in chunks for w in re.findall(r"[a-z]{4,}", c["text"].lower())}
    return col, chunks, {c["id"]: c for c in chunks}, BM25([c["text"] for c in chunks]), eq, vocab


def _run(question: str, k: int):
    col, chunks, by_id, bm25, eq, vocab = _store()
    question = correct_spelling(question, vocab)
    q = eq(question)
    res = col.query(query_embeddings=[q.tolist() if hasattr(q, "tolist") else q], n_results=config.TOP_K_DENSE)
    dense_ids = res["ids"][0]
    dense_sim = {i: 1 - d for i, d in zip(dense_ids, res["distances"][0])}  # cosine distance -> similarity
    sp = bm25.scores(question)
    order = sorted(range(len(chunks)), key=lambda i: -sp[i])[:config.TOP_K_SPARSE]
    sparse = [(chunks[i]["id"], sp[i]) for i in order if sp[i] > 0]
    sparse_ids = [cid for cid, _ in sparse]

    fused: dict[str, float] = {}
    for rank, cid in enumerate(dense_ids):
        fused[cid] = fused.get(cid, 0) + 1 / (config.RRF_K + rank + 1)
    for rank, cid in enumerate(sparse_ids):
        fused[cid] = fused.get(cid, 0) + 1 / (config.RRF_K + rank + 1)
    top = sorted(fused, key=lambda c: -fused[c])[:k]
    out = []
    for cid in top:
        c = dict(by_id[cid])
        c["score"] = round(fused[cid], 4)
        c["dense_sim"] = round(dense_sim.get(cid, 0.0), 3)
        c["dense_rank"] = dense_ids.index(cid) + 1 if cid in dense_ids else None
        c["bm25_rank"] = sparse_ids.index(cid) + 1 if cid in sparse_ids else None
        out.append(c)
    best = max(dense_sim.values()) if dense_sim else 0.0
    brief = lambda cid: {"id": cid, "section": by_id[cid]["section"], "pages": by_id[cid]["pages"]}
    trace = {
        "dense": [dict(brief(c), sim=round(dense_sim[c], 3)) for c in dense_ids],
        "bm25": [dict(brief(c), score=round(v, 2)) for c, v in sparse],
        "fused": [dict(brief(c["id"]), rrf=c["score"], dense_rank=c["dense_rank"], bm25_rank=c["bm25_rank"])
                  for c in out],
        "best_similarity": round(best, 3),
        "threshold": config.MIN_RELEVANCE,
        "searched_as": question,
    }
    return out, best, trace


def retrieve(question: str, k: int = config.TOP_K_FINAL) -> tuple[list[dict], float]:
    """Return (top-k chunks with scores, best dense similarity)."""
    out, best, _ = _run(question, k)
    return out, best


def retrieve_trace(question: str, k: int = config.TOP_K_FINAL) -> dict:
    """Per-stage retrieval results, for the 'How it works' live trace."""
    return _run(question, k)[2]


def all_chunks() -> list[dict]:
    return _store()[1]
