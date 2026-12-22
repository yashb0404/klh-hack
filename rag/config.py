"""Central configuration. Values can be overridden with environment variables or a .env file."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv() -> None:
    env = ROOT / ".env"
    if not env.exists():
        return
    for line in env.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))


_load_dotenv()

PDF_PATH = Path(os.getenv("PDF_PATH", ROOT / "data" / "KLH_Document.pdf"))
CHROMA_DIR = Path(os.getenv("CHROMA_DIR", ROOT / "chroma_db"))
COLLECTION = "klh_academic_rules"

# Embedding model (BAAI bge-small-en-v1.5, 384-dim)
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# Chunking
CHUNK_MAX_CHARS = 1100
CHUNK_OVERLAP_PARAS = 1

# Retrieval
TOP_K_DENSE = 12
TOP_K_SPARSE = 12
TOP_K_FINAL = 7
RRF_K = 60
# If the best dense cosine similarity is below this, the question is treated as out of scope.
MIN_RELEVANCE = float(os.getenv("MIN_RELEVANCE", "0.55"))

# LLM. LLM_PROVIDER: groq | openai | gemini | ollama | anthropic | none
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "").lower()
LLM_MODEL = os.getenv("LLM_MODEL", "")
LLM_TEMPERATURE = 0.0

NOT_AVAILABLE = "The information is not available in the provided document."
