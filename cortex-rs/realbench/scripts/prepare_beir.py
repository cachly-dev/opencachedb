#!/usr/bin/env python3
"""Nicht-Chat-Datensaetze fuer `cortex-realbench ben-fusion`: ein Ordner je Satz -> eine JSON-Datei.

  python3 -I prepare_beir.py <ordner> <aus.json>             (Strom und Auswertung, fuer `ben-fusion`)
  python3 -I prepare_beir.py <ordner> <aus.json> training    (nur Trainingsfragen, fuer `ben --training`)
  python3 -I prepare_beir.py <ordner> <aus.json> pruefung    (nur Testfragen, fuer `ben --pruefung`)
  python3 -I prepare_beir.py <ordner> <aus.json> lernkurve   (FiQA und CoSQA mit langem Strom, fuer `lernkurve`)
  python3 -I prepare_beir.py <ordner> <aus.json> X.json      (andere Stichproben: {"stream": {"scifact": 809, ...}, "eval": 300})

Erwartet (alles von Hugging Face, unveraendert):
  scifact/, fiqa/   corpus.parquet queries.parquet train.tsv test.tsv   (BeIR/<name>, BeIR/<name>-qrels)
  cosqa/            corpus.parquet queries.parquet train.parquet test.parquet   (CoIR-Retrieval/cosqa)
  nfcorpus/         corpus.jsonl queries.jsonl train.tsv test.tsv   (mteb/nfcorpus)

`stream` stammt nur aus den Trainings-, `eval` nur aus den Testfragen des Originals. Eine Testfrage, deren
Wortlaut auch im Strom steht, fliegt heraus. Auswahl nach sha256 der Kennung, also ohne Zufall.

Wortgleiche Dokumente werden zusammengelegt, und die Sammlung wird nach sha256 des Textes geordnet. Beides ist
noetig: CoSQA hat 20 604 Dokumente, aber nur 6 267 verschiedene Texte, gewertet wird je Frage EINE Kopie, und die
Testbelege stehen alle am Ende. Ein lernendes Verfahren koennte sonst lernen, welche Kopie zaehlt.

`training` ist strenger, weil das Modell ausgeliefert wird: Eine Trainingsfrage, die wortgleich im Test (alle
Testfragen, nicht nur die Stichprobe) steht, fliegt heraus. Ebenso jede Frage und jedes Dokument mit "django",
denn bench/swebench-4arm misst auf Django.

`lernkurve`: Der Strom besteht aus den Trainingsfragen, die `training` NICHT gezogen hat. Das Grundmodell Ben v1 kennt
also weder den Strom noch die Auswertung. Alle Testfragen (nicht nur die Stichprobe) sind aus dem Strom entfernt.
"""
import csv, hashlib, json, sys
from pathlib import Path

import pyarrow.parquet as pq

W, OUT = Path(sys.argv[1]), sys.argv[2]
EXTRA = sys.argv[3] if len(sys.argv) > 3 else "beides"
MODE = "beides" if EXTRA.endswith(".json") else EXTRA
assert MODE in ("beides", "training", "pruefung", "lernkurve"), MODE
SPLITS = {"beides": ("stream", "eval"), "training": ("stream",), "pruefung": ("eval",), "lernkurve": ("stream", "eval")}[MODE]
STREAM, EVAL = {"scifact": 350, "fiqa": 650, "cosqa": 650, "nfcorpus": 300}, 200
if EXTRA.endswith(".json"):
    with open(EXTRA, encoding="utf-8") as datei:
        gewaehlt = json.load(datei)
    STREAM, EVAL = gewaehlt["stream"], gewaehlt["eval"]
LERN_STROM, LERN_EVAL = 4000, 300
NAMES = {"scifact": "SciFact", "fiqa": "FiQA", "cosqa": "CoSQA", "nfcorpus": "NFCorpus"}


def table(p):
    if p.suffix == ".jsonl":
        return [json.loads(z) for z in open(p, encoding="utf-8")]
    return pq.read_table(p).to_pylist()


def qrels(d, split):
    p = d / f"{split}.tsv"
    rows = csv.DictReader(open(p, encoding="utf-8"), delimiter="\t") if p.exists() else table(d / f"{split}.parquet")
    out = {}
    for r in rows:
        if float(r["score"]) > 0:
            out.setdefault(str(r["query-id"]), []).append(str(r["corpus-id"]))
    return out


def sample(ids, n):
    return sorted(ids, key=lambda i: hashlib.sha256(i.encode()).hexdigest())[:n]


def training_ids(rel, text, seen, n):
    """Genau die Fragen, die der Modus `training` zieht."""
    rel = [i for i in rel if "django" not in text[i].lower()]
    return [i for i in sample(rel, len(rel)) if text[i].strip().lower() not in seen][:n]


res = []
for name in ("fiqa", "cosqa") if MODE == "lernkurve" else ("scifact", "fiqa", "cosqa", "nfcorpus"):
    d = W / name
    ext = "jsonl" if name == "nfcorpus" else "parquet"
    docs = table(d / f"corpus.{ext}")
    full = {str(r["_id"]): f"{r.get('title') or ''}\n{r['text']}".strip() for r in docs}
    if MODE == "training":
        full = {k: t for k, t in full.items() if "django" not in t.lower()}
    texts = sorted(set(full.values()), key=lambda t: hashlib.sha256(t.encode()).hexdigest())
    at = {t: i for i, t in enumerate(texts)}
    place = {k: at[t] for k, t in full.items()}
    text = {str(r["_id"]): r["text"] for r in table(d / f"queries.{ext}")}
    cases, seen = [], set()
    if MODE in ("training", "lernkurve"):
        seen = {text[i].strip().lower() for i in qrels(d, "test")}
    groesse = (LERN_STROM, LERN_EVAL) if MODE == "lernkurve" else (STREAM[name], EVAL)
    for split, src, n in (("stream", "train", groesse[0]), ("eval", "test", groesse[1])):
        if split not in SPLITS:
            continue
        rel = qrels(d, src)
        if MODE == "training":
            rel = {i: g for i, g in rel.items() if "django" not in text[i].lower()}
        if MODE == "lernkurve" and split == "stream":
            benutzt = set(training_ids(rel, text, seen, STREAM[name]))
            rel = {i: g for i, g in rel.items() if i not in benutzt}
        if MODE == "lernkurve" and split == "eval":
            seen = {c["q"].strip().lower() for c in cases}
        ids = [i for i in sample(rel, len(rel)) if text[i].strip().lower() not in seen]
        for i in ids[:n]:
            if split == "stream":
                seen.add(text[i].strip().lower())
            cases.append({"id": i, "q": text[i], "split": split, "gold": sorted({place[g] for g in rel[i] if g in place})})
    res.append({"name": NAMES[name], "docs": texts, "cases": [c for c in cases if c["gold"]]})
    print(name, len(docs), "Dokumente,", len(texts), "verschiedene,", len(cases), "Fragen")
json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False)
