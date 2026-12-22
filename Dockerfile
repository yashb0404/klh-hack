# Hugging Face Spaces (Docker SDK). Serves the portal on port 7860.
FROM python:3.12-slim

RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH \
    HF_HOME=/home/user/.cache/huggingface PORT=7860 PYTHONUNBUFFERED=1
WORKDIR /home/user/app

# CPU-only torch keeps the image small; then the runtime dependencies
COPY --chown=user requirements-deploy.txt .
RUN pip install --no-cache-dir --user torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir --user -r requirements-deploy.txt

# download the embedding model at build time so the container starts fast
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5')"

COPY --chown=user . .
# rebuild the ChromaDB index from chunks.json (text only in git; no OCR needed in the container)
RUN python -m rag.ingest --from-chunks

EXPOSE 7860
CMD ["python", "app.py"]
