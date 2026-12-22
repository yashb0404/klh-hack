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

**Live demo:** https://klh-hack.vercel.app

A web portal with a chatbot that answers questions about the KL University Y25 B.Tech. AI & DS regulations.
It uses only `data/KLH_Document.pdf` and cites the section name and page for every answer.

## Pages
- **Ask:** the chatbot. Answers stream in with compact citation chips. An Evidence panel shows the cited passages, with the words from your question highlighted and a link that opens the PDF at that page. Follow-up questions keep their context.
- **How it works:** a diagram of the indexing and answering pipelines, with a live retrieval trace (dense, BM25 and fused rankings for any question).
- **Knowledge base:** browse and search every section and chunk in the index.
- **Evaluation:** runs the 10 handout queries and out-of-scope probes live.

## Technology stack
| Layer | Used |
|---|---|
| LLM | Claude Haiku 5.5 (`claude-haiku-5-5`) through the Anthropic API, streamed. Groq, Gemini, OpenAI and Ollama are also supported |
| Embeddings | `BAAI/bge-small-en-v1.5` (sentence-transformers locally; quantized ONNX + ONNX Runtime on Vercel) |
| Vector store | ChromaDB (local); NumPy search over vectors exported from it (Vercel) |
| Keyword search | BM25 with stemming, spelling correction and aliases; merged with dense results by Reciprocal Rank Fusion |
| PDF + tables | PyMuPDF; RapidOCR + OpenCV for the image-only grading tables |
| App | FastAPI (NDJSON streaming) + plain HTML/CSS/JS |
| Hosting | Vercel (one Python function serves pages and API) |

## Run locally

```bash
pip install -r requirements-full.txt   # full install: indexing, OCR, ChromaDB
cp .env.example .env                   # then put your ANTHROPIC_API_KEY in .env
python -m rag.ingest                   # parse PDF + OCR tables -> chunks -> ChromaDB (chroma_db/)
python app.py                          # open http://localhost:8000
```

Python 3.10+. The first run downloads bge-small-en-v1.5 (~130 MB) from Hugging Face. The repo already contains the built chunks (`chroma_db/chunks.json`), so `python -m rag.ingest --from-chunks` rebuilds ChromaDB without OCR.

Run the 10 handout queries plus out-of-scope probes from the command line:

```bash
python tests_queries.py              # full answers with citations
python tests_queries.py --retrieval  # retrieval only (no LLM needed)
```

## Deploy

**Vercel (one deploy, pages + API):** import the GitHub repo at vercel.com/new (Framework Preset: Other), add the environment variable `ANTHROPIC_API_KEY`, and deploy. Vercel installs the slim `requirements.txt`. It runs the same bge-small-en-v1.5 model as a quantized ONNX file (`models/bge-small-onnx/`, made by `scripts_export_onnx.py`) and NumPy search over `chroma_db/vectors_onnx.npy`, the vectors exported from the ChromaDB index (`python -m rag.ingest --onnx-vectors`). ChromaDB and torch build the index locally; they are too large for Vercel's 250 MB function limit. `vercel.json` rewrites every request to the app, and `app.py` restores the original path.

**Hugging Face Spaces (Docker), alternative:** create a Docker Space, add `ANTHROPIC_API_KEY` as a secret, and push this repo. The Dockerfile installs CPU-only torch and rebuilds ChromaDB from `chroma_db/chunks.json`.

## Project layout

| File | Purpose |
|---|---|
| `rag/ingest.py` | PDF parsing, tables (vector + OCR of image tables), section-aware chunking, indexing, vector export |
| `rag/embeddings.py` | bge-small-en-v1.5 via sentence-transformers (local) |
| `rag/onnx_embed.py` | The same model via ONNX Runtime (Vercel) |
| `rag/retriever.py` | Hybrid retrieval: dense (ChromaDB or NumPy) + BM25, spelling correction, RRF, live trace |
| `rag/pipeline.py` | Follow-up rewriting, grounded prompt, citation mapping, out-of-scope handling, streaming |
| `rag/llm.py` | Provider-agnostic LLM calls (Anthropic / Groq / Gemini / OpenAI / Ollama) |
| `app.py` | FastAPI app: pages, API, PDF links |
| `static/` | Dashboard UI (Ask, How it works, Knowledge base, Evaluation) |
| `api/index.py`, `vercel.json` | Vercel entrypoint and routing |
| `tests_queries.py` | Handout queries and out-of-scope probes |
| `DESIGN.md` | One-page note on chunking, retrieval and prompt design |

## Notes
- Citations show the **PDF page** and the number **printed** on the page, for example "p. 11 (printed 12)". In this document the printed number is always the PDF page + 1.
- The LLM provider is auto-detected from whichever key is set (Anthropic first). Override it with `LLM_PROVIDER` / `LLM_MODEL`. With no key set, the portal shows the top retrieved passages instead of a generated answer.
