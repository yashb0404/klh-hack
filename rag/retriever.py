"""Hybrid retrieval: bge-small dense search in ChromaDB + BM25 keyword search, fused with RRF."""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from functools import lru_cache

from . import config
from .embeddings import embed_query

_STOP = set("""a an the of to in on for and or is are be by with at from as it this that what which who whom
how when where can i my me do does did will shall would should must have has had any all about there their
they them we you your if not no than then so such into under over per""".split())


def _tok(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9+%.]+", text.lower().replace("-", " ")) if t not in _STOP]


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


@lru_cache(maxsize=1)
def _store():
    import chromadb
    client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    col = client.get_collection(config.COLLECTION)
    chunks = json.loads((config.CHROMA_DIR / "chunks.json").read_text(encoding="utf-8"))
    return col, chunks, {c["id"]: c for c in chunks}, BM25([c["text"] for c in chunks])


def _run(question: str, k: int):
    col, chunks, by_id, bm25 = _store()
    res = col.query(query_embeddings=[embed_query(question)], n_results=config.TOP_K_DENSE)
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
