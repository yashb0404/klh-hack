"""bge-small-en-v1.5 as a quantized ONNX model: same model, no torch. Used by the slim (Vercel) deployment.
CLS pooling + L2 normalisation, exactly like sentence-transformers does for bge."""
from functools import lru_cache

import numpy as np

from . import config

ONNX_DIR = config.ROOT / "models" / "bge-small-onnx"


@lru_cache(maxsize=1)
def _load():
    import onnxruntime as ort
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(ONNX_DIR / "tokenizer.json"))
    tok.enable_truncation(512)
    tok.enable_padding(pad_id=0, pad_token="[PAD]")
    sess = ort.InferenceSession(str(ONNX_DIR / "model_quantized.onnx"), providers=["CPUExecutionProvider"])
    return tok, sess


def encode(texts: list[str]) -> np.ndarray:
    tok, sess = _load()
    out = []
    for i in range(0, len(texts), 16):
        enc = tok.encode_batch(texts[i:i + 16])
        feed = {
            "input_ids": np.array([e.ids for e in enc], dtype=np.int64),
            "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64),
            "token_type_ids": np.array([e.type_ids for e in enc], dtype=np.int64),
        }
        cls = sess.run(None, feed)[0][:, 0]
        out.append(cls / np.linalg.norm(cls, axis=1, keepdims=True))
    return np.vstack(out).astype(np.float32)


def embed_query(text: str) -> np.ndarray:
    return encode([config.BGE_QUERY_PREFIX + text])[0]
