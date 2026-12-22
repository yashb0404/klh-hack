"""Web portal: FastAPI backend + single-page chat UI.
Run:  python app.py   then open http://localhost:8000
"""
from rag.retriever import vector_backend

if vector_backend() == "chroma":
    from rag.embeddings import _model  # load torch before onnxruntime/chromadb (Windows DLL order)
    _model()

from pathlib import Path  # noqa: E402

from fastapi import FastAPI  # noqa: E402
from fastapi.responses import FileResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from rag import config, llm  # noqa: E402
from rag.pipeline import answer, answer_stream  # noqa: E402
from rag.retriever import all_chunks, retrieve_trace  # noqa: E402

from rag.retriever import retrieve  # noqa: E402

retrieve("warm up")  # load ChromaDB + build BM25 now, so the first real question is fast
app = FastAPI(title="KLH Academic Rules Assistant")
STATIC = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=STATIC), name="static")
app.mount("/doc", StaticFiles(directory=config.PDF_PATH.parent), name="doc")


class RestoreVercelPath:
    """vercel.json rewrites every request to /api/index?__path=<original path>; put the original
    path back before routing. Does nothing when running locally."""
    def __init__(self, inner):
        self.inner = inner

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            from urllib.parse import parse_qsl, urlencode
            params = parse_qsl(scope.get("query_string", b"").decode(), keep_blank_values=True)
            original = next((v for k, v in params if k == "__path"), None)
            if original is not None:
                path = "/" + original.lstrip("/")
                rest = urlencode([(k, v) for k, v in params if k != "__path"])
                scope = dict(scope, path=path, raw_path=path.encode(), query_string=rest.encode())
        await self.inner(scope, receive, send)


app.add_middleware(RestoreVercelPath)


class Ask(BaseModel):
    question: str
    history: list[dict] = []  # earlier turns of this chat, [{"q": ..., "a": ...}], newest last


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/status")
def status():
    return {"llm": f"{llm.provider()}:{llm.model_name()}", "embedder": config.EMBED_MODEL,
            "pdf": config.PDF_PATH.name}


@app.get("/api/stats")
def stats():
    chunks = all_chunks()
    sections: dict[str, dict] = {}
    for c in chunks:
        s = sections.setdefault(c["section"], {"section": c["section"], "chunks": 0, "pages": set(), "tables": 0})
        s["chunks"] += 1
        s["pages"].update(c["pages"])
        s["tables"] += int(c["has_table"])
    pages = max(p for c in chunks for p in c["pages"])
    return {
        "pages": pages, "chunks": len(chunks), "sections": len(sections),
        "tables": sum(int(c["has_table"]) for c in chunks),
        "avg_chunk_chars": round(sum(len(c["text"]) for c in chunks) / len(chunks)),
        "embedder": config.EMBED_MODEL, "dim": 384, "llm": f"{llm.provider()}:{llm.model_name()}",
        "top_k": config.TOP_K_FINAL, "threshold": config.MIN_RELEVANCE, "rrf_k": config.RRF_K,
        "section_list": [dict(v, pages=sorted(v["pages"])) for v in sections.values()],
    }


@app.get("/api/chunks")
def chunks():
    return all_chunks()


@app.get("/api/testset")
def testset():
    # only the questions from the handout; answers are always generated live
    from tests_queries import OUT_OF_SCOPE, QUERIES
    return {"handout": QUERIES, "out_of_scope": OUT_OF_SCOPE}


@app.post("/api/trace")
def trace(body: Ask):
    return retrieve_trace(body.question)


@app.post("/api/ask/stream")
def ask_stream(body: Ask):
    import json
    from fastapi.responses import StreamingResponse

    def gen():
        try:
            for ev in answer_stream(body.question, body.history):
                yield json.dumps(ev) + "\n"
        except Exception as e:  # noqa: BLE001
            yield json.dumps({"type": "final", "answer": f"Error while answering: {e}", "sources": [],
                              "found": False}) + "\n"
    return StreamingResponse(gen(), media_type="application/x-ndjson")


@app.post("/api/ask")
def ask(body: Ask):
    try:
        return answer(body.question, body.history)
    except Exception as e:  # noqa: BLE001
        return {"answer": f"Error while answering: {e}", "sources": [], "found": False}


if __name__ == "__main__":
    import os

    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
