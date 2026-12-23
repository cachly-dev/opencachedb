#!/usr/bin/env python3
"""Neuronale Punkte fuer `cortex-realbench ltr --scores name=datei`.

  python3 -I score_onnx.py ce|dense|colbert <modellordner> <pool.jsonl> <aus.jsonl> [--laenge 256] [--threads 4] [--jede a,b,c]
                          [--nur-eval | --nur-strom] [--teil i/n] [--zeiten datei]

  ce       Cross-Encoder: ein Lauf je Paar (Frage, Einheit)
  dense    Bi-Encoder, CLS-Vektor, Kosinus (Frage-Vorspann von bge-en-v1.5)
  colbert  MaxSim ueber Token-Vektoren (Vorspann [unused0]/[unused1] wie answerai-colbert-small-v1)

Modellordner: model.onnx + tokenizer.json. pool.jsonl kommt aus `ltr --dump`. `--jede a,b,c` nimmt je
Datensatz (LoCoMo, LongMemEval, BEAM) nur jede a-te, b-te, c-te Frage: Stichprobe fuer grosse Modelle.
`--nur-eval` rechnet nur Zeilen mit `eval: true` (aus `ben-fusion --dump`), `--nur-strom` nur die anderen (Lehrer fuer
das Training: keine Auswertungsfrage dabei), `--teil i/n` davon jede n-te ab i.
`--zeiten` schreibt ms je Frage (ganzer Pool, mit Tokenisierung) je Datensatz und den Spitzenspeicher.
Braucht onnxruntime, numpy, tokenizers==0.22.1. Kein Netzaufruf.
"""
import argparse, json, time
import numpy as np, onnxruntime as ort
from tokenizers import Tokenizer

ap = argparse.ArgumentParser()
ap.add_argument("art", choices=["ce", "dense", "colbert"])
ap.add_argument("modell"), ap.add_argument("pool"), ap.add_argument("aus")
ap.add_argument("--laenge", type=int, default=256)
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--jede", default="1,1,1")
ap.add_argument("--nur-eval", action="store_true")
ap.add_argument("--nur-strom", action="store_true")
ap.add_argument("--teil", default="0/1")
ap.add_argument("--zeiten")
a = ap.parse_args()
jede = [int(x) for x in a.jede.split(",")]
teil, teile = (int(x) for x in a.teil.split("/"))
zeiten = {}

opt = ort.SessionOptions()
opt.intra_op_num_threads = a.threads
netz = ort.InferenceSession(a.modell + "/model.onnx", opt, providers=["CPUExecutionProvider"])
felder = [i.name for i in netz.get_inputs()]
tok = Tokenizer.from_file(a.modell + "/tokenizer.json")
tok.enable_truncation(a.laenge, strategy="only_second" if a.art == "ce" else "longest_first")
tok.no_padding()
fuell = next(i for i in (tok.token_to_id("[PAD]"), tok.token_to_id("<pad>")) if i is not None)


def rechne(texte, lies, stapel=16):
    """Nach Laenge sortiert in Stapeln; Ergebnis in Eingabefolge."""
    enc = tok.encode_batch(texte)
    folge, aus = sorted(range(len(enc)), key=lambda i: len(enc[i].ids)), [None] * len(enc)
    for j in range(0, len(folge), stapel):
        ix = folge[j : j + stapel]
        form = (len(ix), max(len(enc[i].ids) for i in ix))
        ids, maske, typ = np.full(form, fuell, np.int64), np.zeros(form, np.int64), np.zeros(form, np.int64)
        for z, i in enumerate(ix):
            n = len(enc[i].ids)
            ids[z, :n], maske[z, :n], typ[z, :n] = enc[i].ids, 1, enc[i].type_ids
        ein = {"input_ids": ids, "attention_mask": maske, "token_type_ids": typ}
        y = netz.run(None, {f: ein[f] for f in felder})[0]
        for z, i in enumerate(ix):
            aus[i] = lies(y[z], maske[z] == 1)
    return aus


def einheit(v):
    return (v / np.linalg.norm(v, axis=-1, keepdims=True)).astype(np.float32)


punkt = lambda y, m: float(np.ravel(y)[-1])
lies = {"ce": punkt, "dense": lambda y, m: einheit(y[0]), "colbert": lambda y, m: einheit(y[m])}[a.art]
vor_frage, vor_text = {
    "ce": ("", ""),
    "dense": ("Represent this sentence for searching relevant passages: ", ""),
    "colbert": ("[unused0] ", "[unused1] "),
}[a.art]

speicher, gezaehlt, fertig, t0 = {}, {}, 0, time.time()
with open(a.pool, encoding="utf-8") as ein, open(a.aus, "w", encoding="utf-8") as aus:
    for zeile in ein:
        d = json.loads(zeile)
        if a.nur_eval and not d["eval"] or a.nur_strom and d["eval"]:
            continue
        ds = d["ds"]
        gezaehlt[ds] = gezaehlt.get(ds, 0) + 1
        if (gezaehlt[ds] - 1) % (jede[ds] if ds < len(jede) else 1) or (gezaehlt[ds] - 1) % teile != teil:
            continue
        texte = [t[:6000] or "-" for t in d["texts"]]
        t = time.perf_counter()
        if a.art == "ce":
            s = rechne([(d["q"], t) for t in texte], lies)
        else:
            neu = [t for t in dict.fromkeys(texte) if t not in speicher]
            speicher.update(zip(neu, rechne([vor_text + t for t in neu], lies)))
            q = rechne([vor_frage + d["q"]], lies)[0]
            s = [float(q @ speicher[t]) if a.art == "dense" else float((q @ speicher[t].T).max(1).mean()) for t in texte]
            if len(speicher) > 20_000:
                speicher.clear()
        zeiten.setdefault(ds, []).append((time.perf_counter() - t) * 1e3)
        aus.write(json.dumps({"id": d["id"], "s": s}) + "\n")
        fertig += 1
        if fertig % 200 == 0:
            print(fertig, f"{time.time() - t0:.0f} s", flush=True)
print("fertig", fertig, f"{time.time() - t0:.0f} s")
if a.zeiten:
    rss = next(z.split()[1] for z in open("/proc/self/status") if z.startswith("VmHWM"))
    json.dump({"ms": zeiten, "rss_mib": int(rss) / 1024, "threads": a.threads}, open(a.zeiten, "w"))
