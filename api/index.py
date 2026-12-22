"""Vercel entrypoint: serves the whole portal (pages + API) from one Python function.

vercel.json rewrites every request to /api/index?__path=/<original path>. Vercel hands the function
the rewritten path, so this wrapper puts the original path back before FastAPI routes the request."""
import os
import sys
from pathlib import Path
from urllib.parse import parse_qsl, urlencode

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("VECTOR_BACKEND", "numpy")  # no ChromaDB/torch on Vercel

from app import app as fastapi_app  # noqa: E402


async def app(scope, receive, send):
    if scope["type"] in ("http", "websocket"):
        params = parse_qsl(scope.get("query_string", b"").decode(), keep_blank_values=True)
        original = next((v for k, v in params if k == "__path"), None)
        if original is not None:
            path = "/" + original.lstrip("/")
            rest = [(k, v) for k, v in params if k != "__path"]
            scope = dict(scope, path=path, raw_path=path.encode(), query_string=urlencode(rest).encode())
    await fastapi_app(scope, receive, send)
