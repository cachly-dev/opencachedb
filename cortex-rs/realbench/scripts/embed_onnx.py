#!/usr/bin/env python3
"""Wie `embed_st.py`, aber ohne PyTorch: bge-small-en-v1.5 als ONNX (onnxruntime, CPU).
CLS-Vektor, L2-normiert, höchstens 256 Token je Text, kein Abfrage-Präfix (wie `embed_st.py`).
Schreibt den Cache für `cortex-realbench public --emb-cache FILE` (offline, bitgleich wiederholbar).

    python3 -I embed_onnx.py texts.json bge-dir cache.json

`bge-dir` enthält `model.onnx` (onnx/model.onnx) und `tokenizer.json` aus BAAI/bge-small-en-v1.5.
"""
import json, os, sys
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

texts = json.load(open(sys.argv[1], encoding="utf-8"))
d = sys.argv[2]
tok = Tokenizer.from_file(os.path.join(d, "tokenizer.json"))
tok.enable_truncation(256)
tok.enable_padding(pad_id=0, pad_token="[PAD]")
opt = ort.SessionOptions()
opt.intra_op_num_threads = os.cpu_count() or 1
sess = ort.InferenceSession(os.path.join(d, "model.onnx"), opt, providers=["CPUExecutionProvider"])
names = {i.name for i in sess.get_inputs()}
order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
vecs = [None] * len(texts)
for s in range(0, len(order), 64):
    idx = order[s:s + 64]
    enc = tok.encode_batch([texts[i] for i in idx])
    feed = {"input_ids": np.array([e.ids for e in enc], dtype=np.int64),
            "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64)}
    if "token_type_ids" in names:
        feed["token_type_ids"] = np.zeros_like(feed["input_ids"])
    cls = sess.run(None, feed)[0][:, 0, :]
    cls = cls / np.linalg.norm(cls, axis=1, keepdims=True)
    for i, v in zip(idx, cls):
        vecs[i] = [round(float(x), 6) for x in v]
    if s % 6400 == 0:
        print(f"{s}/{len(texts)}", file=sys.stderr, flush=True)
json.dump({"model": "BAAI/bge-small-en-v1.5@onnx", "dim": len(vecs[0]),
           "items": [[t, v] for t, v in zip(texts, vecs)]}, open(sys.argv[3], "w", encoding="utf-8"))
print(len(texts), len(vecs[0]))
