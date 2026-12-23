#!/usr/bin/env python3
"""Teilvektoren (4 bis 8 je Text) fuer `cortex-realbench ben --teile <ordner>`.

  python3 -I embed_segments.py <modellordner> <pool.jsonl> <ausgabeordner> [--teil i/n]

Modellordner und pool.jsonl wie bei `embed_tokens.py`. Je Text EIN Encoderlauf, danach Mittelwerte ueber
zusammenhaengende Tokenabschnitte ("late chunking"). Der Encoder sieht nur den Text selbst: mit den zwei Beitraegen
davor als Kontext fiel nDCG@10 des besten Teils auf BEAM von 43 auf 25 und auf LoCoMo von 50 auf 48 (Strom-Fragen),
weil sich Nachbarn dann kaum noch unterscheiden.

Schreibt teile-<i>.bin (je Text: u32 Zeilen, dann Zeilen x 384 x i8) und keys-<i>.jsonl. Schluessel:
"q" + Frage (eine Zeile je Token), "d" + Text.
Es wird nichts an Daten angepasst, auch keine Projektion.
"""
import argparse, hashlib, json, os, struct, time
import numpy as np, onnxruntime as ort
from tokenizers import Tokenizer

ap = argparse.ArgumentParser()
ap.add_argument("modell"), ap.add_argument("pool"), ap.add_argument("aus")
ap.add_argument("--teil", default="0/1")
ap.add_argument("--threads", type=int, default=4)
a = ap.parse_args()
teil, teile = (int(x) for x in a.teil.split("/"))
VOR = "Represent this sentence for searching relevant passages: "
LAENGE = 256
opt = ort.SessionOptions()
opt.intra_op_num_threads = a.threads
netz = ort.InferenceSession(a.modell + "/model.onnx", opt, providers=["CPUExecutionProvider"])
felder = [i.name for i in netz.get_inputs()]
tok = Tokenizer.from_file(a.modell + "/tokenizer.json")
tok.no_truncation()
tok.no_padding()
CLS, SEP = tok.token_to_id("[CLS]"), tok.token_to_id("[SEP]")
roh = lambda t: tok.encode(t, add_special_tokens=False).ids


def lauf(zeilen):
    """zeilen: (Vorspann-Token, eigene Token). Gibt die Vektoren der eigenen Token zurueck."""
    folgen = [[CLS] + k + e + [SEP] for k, e in zeilen]
    form = (len(folgen), max(map(len, folgen)))
    ids, maske = np.zeros(form, np.int64), np.zeros(form, np.int64)
    for z, f in enumerate(folgen):
        ids[z, : len(f)], maske[z, : len(f)] = f, 1
    ein = {"input_ids": ids, "attention_mask": maske, "token_type_ids": np.zeros_like(ids)}
    y = netz.run(None, {f: ein[f] for f in felder})[0]
    return [y[z, 1 + len(k) : 1 + len(k) + len(e)] for z, (k, e) in enumerate(zeilen)]


def abschnitte(v):
    k = min(len(v), max(4, min(8, round(len(v) / 16))))
    grenzen = [len(v) * i // k for i in range(k + 1)]
    n = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
    return np.stack([n[x:y].mean(0) for x, y in zip(grenzen, grenzen[1:])])


fragen, texte = {}, {}
for zeile in open(a.pool, encoding="utf-8"):
    d = json.loads(zeile)
    fragen[d["q"]] = None
    for t in d["texts"]:
        texte[t] = None
mein = lambda k: int(hashlib.sha256(k.encode()).hexdigest()[:8], 16) % teile == teil
os.makedirs(a.aus, exist_ok=True)
keys, t0 = [], time.time()
with open(f"{a.aus}/teile-{teil}.bin", "wb") as f:

    def ablegen(k, v):
        v = np.round(v / np.maximum(np.abs(v).max(1, keepdims=True), 1e-9) * 127).astype(np.int8)
        f.write(struct.pack("<I", len(v)) + v.tobytes())
        keys.append(k)

    vor = roh(VOR)
    for q in filter(mein, fragen):
        ablegen("q" + q, lauf([(vor, roh(q)[:LAENGE] or [SEP])])[0])
    folge = [("d" + t, roh(t[:6000] or "-")[: LAENGE - 2]) for t in texte if mein(t)]
    folge.sort(key=lambda z: len(z[1]))
    for i in range(0, len(folge), 32):
        satz = folge[i : i + 32]
        for (k, _), v in zip(satz, lauf([([], e or [SEP]) for _, e in satz])):
            ablegen(k, abschnitte(v))
        if i % 3200 == 0:
            print(i, "/", len(folge), f"{time.time() - t0:.0f} s", flush=True)
with open(f"{a.aus}/keys-{teil}.jsonl", "w") as f:
    f.writelines(json.dumps(k) + "\n" for k in keys)
print("fertig", len(keys), f"{time.time() - t0:.0f} s")
