---
title: KLH Academic Rules Assistant
emoji: 📘
colorFrom: blue
colorTo: yellow
sdk: docker
app_port: 7860
pinned: false
---

# KLH Academic Rules Assistant (RAG)

A web portal with a chatbot that answers questions about the KL University Y25 B.Tech. AI & DS regulations.
It uses only `data/KLH_Document.pdf` and cites the section name and page for every answer.

**Stack:** PyMuPDF and RapidOCR (OCR for the image tables) · ChromaDB · `BAAI/bge-small-en-v1.5` embeddings · BM25 · Claude (or Groq/Gemini/OpenAI/Ollama) · FastAPI + vanilla JS UI.

## Setup

```bash
pip install -r requirements-full.txt   # full install: indexing, OCR, ChromaDB
cp .env.example .env          # then put your ANTHROPIC_API_KEY (or another provider key) in .env
python -m rag.ingest          # parse PDF + OCR tables -> chunks -> ChromaDB (chroma_db/)
python app.py                 # open http://localhost:8000
```

**Deploy on Vercel (one deploy, pages + API):** import the GitHub repo at vercel.com/new, add the environment variable `ANTHROPIC_API_KEY`, and deploy. Vercel installs the slim `requirements.txt`: the same bge-small-en-v1.5 model as a quantized ONNX file (`models/bge-small-onnx/`, made by `scripts_export_onnx.py`) and numpy search over `chroma_db/vectors_onnx.npy`, the vectors exported from the ChromaDB index. ChromaDB and torch are used locally to build the index; they are too large for Vercel's 250 MB function limit.

**Deploy (Hugging Face Spaces, Docker):** create a Docker Space, add `ANTHROPIC_API_KEY` under *Settings → Variables and secrets*, then push this repo to it. The Dockerfile installs CPU-only torch, caches the embedding model and rebuilds ChromaDB from `chroma_db/chunks.json` (`python -m rag.ingest --from-chunks`), so no OCR runs in the container.

Python 3.10+. The first run downloads bge-small-en-v1.5 (~130 MB) from Hugging Face.

Run all 10 handout queries plus out-of-scope probes from the command line:

```bash
python tests_queries.py              # full answers with citations
python tests_queries.py --retrieval  # retrieval only (no LLM needed)
```

## Project layout

| File | Purpose |
|---|---|
| `rag/ingest.py` | PDF parsing, table extraction (vector tables + OCR of image tables), section-aware chunking, indexing |
| `rag/embeddings.py` | bge-small-en-v1.5 encoder (with the bge query instruction prefix) |
| `rag/retriever.py` | Hybrid retrieval: ChromaDB dense + BM25, Reciprocal Rank Fusion |
| `rag/pipeline.py` | Grounded prompt, citation mapping, out-of-scope handling |
| `rag/llm.py` | Provider-agnostic LLM call (Anthropic / Groq / Gemini / OpenAI / Ollama) |
| `app.py`, `static/index.html` | Web portal |
| `DESIGN.md` | One-page note on chunking, retrieval and prompt design |

## LLM configuration (`.env`)

The provider is auto-detected from whichever key is set (Anthropic first). To override it:
`LLM_PROVIDER=groq` and `LLM_MODEL=llama-3.3-70b-versatile`, for example. With no key set, the portal still runs but shows the top retrieved passages instead of a generated answer.

Page numbers are **PDF page numbers**. The footer printed on each page of the document is one higher; the UI's source cards show the PDF page and link straight to it.
