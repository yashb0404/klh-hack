"""bge-small-en-v1.5 embeddings (normalised, so cosine == dot product)."""
from functools import lru_cache

from . import config


@lru_cache(maxsize=1)
def _model():
    from sentence_transformers import SentenceTransformer
    try:  # use the local cache without contacting the Hub (faster start, works offline)
        return SentenceTransformer(config.EMBED_MODEL, device="cpu", local_files_only=True)
    except Exception:  # noqa: BLE001  first run: download the model
        return SentenceTransformer(config.EMBED_MODEL, device="cpu")


def embed_passages(texts: list[str]) -> list[list[float]]:
    return _model().encode(texts, normalize_embeddings=True, batch_size=32).tolist()


def embed_query(text: str) -> list[float]:
    # bge models expect an instruction prefix on short retrieval queries
    return _model().encode(config.BGE_QUERY_PREFIX + text, normalize_embeddings=True).tolist()
