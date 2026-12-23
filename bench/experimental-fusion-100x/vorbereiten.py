"""Macht aus den geprüften Datensätzen `corpus.txt` (ein Text je Zeile) und `queries_<name>.tsv` (Frage, Tab,
Zeilennummern der Belege). Aufruf über `daten.sh`: vorbereiten.py <daten> <ziel>."""

import csv
import json
import sys

import pyarrow.parquet as pq

source, target = sys.argv[1:]
docs, row_of, questions = [], {}, {}


def clean(text):
    return " ".join(text.split())


def add(name, r):
    row_of[name, str(r["_id"])] = len(docs)
    docs.append(clean((r.get("title") or "") + " " + r["text"]))


# FiQA zuerst: die ersten 57 638 Zeilen sind genau dieser Datensatz.
for name in ["fiqa", "cosqa", "scifact"]:
    for r in pq.read_table(f"{source}/{name}/corpus.parquet").to_pylist():
        add(name, r)
    for r in pq.read_table(f"{source}/{name}/queries.parquet").to_pylist():
        questions[name, str(r["_id"])] = clean(r["text"])
with open(f"{source}/nfcorpus/corpus.jsonl") as f:
    for line in f:
        add("nfcorpus", json.loads(line))
with open(f"{source}/nfcorpus/queries.jsonl") as f:
    for r in map(json.loads, f):
        questions["nfcorpus", str(r["_id"])] = clean(r["text"])

with open(f"{target}/corpus.txt", "w") as f:
    f.writelines(d + "\n" for d in docs)
for name in ["fiqa", "scifact", "nfcorpus"]:
    relevant = {}
    with open(f"{source}/{name}/test.tsv") as f:
        for q, d, grade in csv.reader(f, delimiter="\t"):
            if q != "query-id" and int(grade) > 0:
                relevant.setdefault(q, []).append(str(row_of[name, d]))
    with open(f"{target}/queries_{name}.tsv", "w") as f:
        f.writelines(f"{questions[name, q]}\t{','.join(rows)}\n" for q, rows in relevant.items())
    print(name, len(relevant), "Fragen")
print(len(docs), "Texte")
