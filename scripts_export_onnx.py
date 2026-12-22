"""Export BAAI/bge-small-en-v1.5 (from the local HF cache) to a quantized ONNX model for the slim
(Vercel) deployment, and write the chunk vectors computed with that same ONNX model.
Run: python scripts_export_onnx.py"""
import json, shutil
from pathlib import Path

import torch
from sentence_transformers import SentenceTransformer

OUT = Path("models/bge-small-onnx"); OUT.mkdir(parents=True, exist_ok=True)
st = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cpu", local_files_only=True)
bert, tok = st[0].auto_model.eval(), st.tokenizer
tok.save_pretrained(OUT / "tok")
shutil.copy(OUT / "tok" / "tokenizer.json", OUT / "tokenizer.json")
shutil.rmtree(OUT / "tok")

class Wrap(torch.nn.Module):
    def __init__(self, m): super().__init__(); self.m = m
    def forward(self, input_ids, attention_mask, token_type_ids):
        return self.m(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids).last_hidden_state

ex = tok(["hello world"], return_tensors="pt")
fp32 = OUT / "model_fp32.onnx"
torch.onnx.export(Wrap(bert), (ex["input_ids"], ex["attention_mask"], ex["token_type_ids"]), str(fp32),
                  input_names=["input_ids", "attention_mask", "token_type_ids"], output_names=["last_hidden_state"],
                  dynamic_axes={k: {0: "b", 1: "s"} for k in ["input_ids", "attention_mask", "token_type_ids", "last_hidden_state"]},
                  opset_version=17, dynamo=False)
from onnxruntime.quantization import QuantType, quantize_dynamic
quantize_dynamic(str(fp32), str(OUT / "model_quantized.onnx"), weight_type=QuantType.QInt8)
fp32.unlink()
for f in OUT.iterdir(): print(f.name, round(f.stat().st_size / 1e6, 1), "MB")
