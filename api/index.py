"""Vercel entrypoint (fallback): the portal app. Path restoring lives in app.py (RestoreVercelPath)."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("VECTOR_BACKEND", "numpy")  # no ChromaDB/torch on Vercel

from app import app  # noqa: E402,F401
