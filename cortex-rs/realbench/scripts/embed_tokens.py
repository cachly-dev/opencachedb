#!/usr/bin/env python3
"""CLS- und Token-Vektoren fuer `cortex-realbench ben-fusion --vektoren <ordner>`.

  python3 -I embed_tokens.py <modellordner> <pool.jsonl> <ausgabeordner> --pca-aus 2,6

Modellordner: model.onnx + tokenizer.json (bge-small-en-v1.5). pool.jsonl kommt aus `ben-fusion --dump`.
Token werden auf 64 Dimensionen projiziert und als i8 abgelegt. Die Projektion sieht nur Texte der mit
`--pca-aus` genannten Datensaetze: das sind die Einstell-Datensaetze, nie ein Zieldatensatz.
Schreibt vec.bin (je Text: u32 Token, CLS 384 x f32, Token n x 64 x i8), keys.jsonl und frage-ms.json.
"""
import argparse, json, os, struct, time
import numpy as np, onnxruntime as ort
from tokenizers import Tokenizer

ap = argparse.ArgumentParser()
ap.add_argument("modell"), ap.add_argument("pool"), ap.add_argument("aus")
ap.add_argument("--pca-aus", required=True)
ap.add_argument("--laenge", type=int, default=256)
ap.add_argument("--threads", type=int, default=4)
a = ap.parse_args()
VOR = "Represent this sentence for searching relevant passages: "  # Frage-Vorspann der Modellkarte
P = 64
opt = ort.SessionOptions()
opt.intra_op_num_threads = a.threads
netz = ort.InferenceSession(a.modell + "/model.onnx", opt, providers=["CPUExecutionProvider"])
felder = [i.name for i in netz.get_inputs()]
tok = Tokenizer.from_file(a.modell + "/tokenizer.json")
tok.enable_truncation(a.laenge)
tok.no_padding()
VOR_N = len(tok.encode(VOR).ids) - 2
einheit = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


def lauf(texte, ab):
    enc = tok.encode_batch(texte)
    form = (len(enc), max(len(e.ids) for e in enc))
    ids, maske = np.zeros(form, np.int64), np.zeros(form, np.int64)
    for z, e in enumerate(enc):
        ids[z, : len(e.ids)], maske[z, : len(e.ids)] = e.ids, 1
    ein = {"input_ids": ids, "attention_mask": maske, "token_type_ids": np.zeros_like(ids)}
    y = netz.run(None, {f: ein[f] for f in felder})[0]
    return [(einheit(y[z, 0]), einheit(y[z, 1 + ab : len(e.ids) - 1])) for z, e in enumerate(enc)]


pca_ds = {int(x) for x in a.pca_aus.split(",")}
fragen, texte, probe = {}, {}, {}
for zeile in open(a.pool, encoding="utf-8"):
    d = json.loads(zeile)
    fragen[d["q"]] = None
    for t in d["texts"]:
        texte[t] = None
        if d["ds"] in pca_ds:
            probe[t] = None
os.makedirs(a.aus, exist_ok=True)
probe = list(probe)[:: max(1, len(probe) // 1000)]
x = np.concatenate([v[1] for i in range(0, len(probe), 16) for v in lauf(probe[i : i + 16], 0)])
mitte = x.mean(0)
basis = np.linalg.eigh(np.cov((x - mitte).T))[1][:, ::-1][:, :P]
print("Projektion aus", len(probe), "Texten,", len(x), "Token", flush=True)

keys, t0 = [], time.time()
with open(a.aus + "/vec.bin", "wb") as f:

    def ablegen(k, v):
        t = np.round(einheit((v[1] - mitte) @ basis) * 127).astype(np.int8)
        f.write(struct.pack("<I", len(t)) + v[0].astype("<f4").tobytes() + t.tobytes())
        keys.append(k)

    ms = []
    for q in fragen:  # einzeln wie im Betrieb, darum ist das zugleich die Zeitmessung
        t = time.perf_counter()
        v = lauf([VOR + q], VOR_N)[0]
        ms.append((time.perf_counter() - t) * 1e3)
        ablegen("q" + q, v)
    folge = sorted(texte, key=len)
    for i in range(0, len(folge), 32):
        teil = folge[i : i + 32]
        for t, v in zip(teil, lauf([t[:6000] or "-" for t in teil], 0)):
            ablegen("d" + t, v)
        if i % 6400 == 0:
            print(i, "/", len(folge), f"{time.time() - t0:.0f} s", flush=True)
with open(a.aus + "/keys.jsonl", "w") as f:
    f.writelines(json.dumps(k) + "\n" for k in keys)
ms.sort()
rss = next(z.split()[1] for z in open("/proc/self/status") if z.startswith("VmHWM"))
json.dump({"p50": ms[len(ms) // 2], "p99": ms[len(ms) * 99 // 100], "threads": a.threads, "rss_mib": int(rss) / 1024},
          open(a.aus + "/frage-ms.json", "w"))
print("fertig", len(keys), f"{time.time() - t0:.0f} s")
