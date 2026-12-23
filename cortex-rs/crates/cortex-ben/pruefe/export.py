"""Exportiert echte Daten fuer `examples/realdata.rs`. Nur oeffentliche Datensaetze und Modelle.

  python3 export.py <ordner>     (braucht onnx onnxruntime numpy pyarrow tokenizers==0.22.1)

Erwartet im Ordner:
  data/hotpot.parquet            hotpotqa/hotpot_qa, distractor/validation
  data/paws-dev.parquet|-test    google-research-datasets/paws, labeled_final
  m/bge  m/ce6  m/m3             je tokenizer.json + model.onnx (bge-small-en-v1.5 fp32,
                                 ms-marco-MiniLM-L-6-v2 int8, bge-reranker-v2-m3 int8)
Schreibt hotpot.bin, links.bin, paws.bin und latenz.json.
"""
import json, re, struct, sys, time
from pathlib import Path
import numpy as np, onnxruntime as ort, pyarrow.parquet as pq
from tokenizers import Tokenizer

W = Path(sys.argv[1]); P = 64; DOC_MAX = 192; Q_MAX = 64
HOTPOT_DEV, HOTPOT_TEST, PAWS_DEV, PAWS_TEST = 300, 900, 1000, 2000


def session(name, threads=4):
    o = ort.SessionOptions(); o.intra_op_num_threads = threads
    s = ort.InferenceSession(str(W / "m" / name / "model.onnx"), o, providers=["CPUExecutionProvider"])
    return s, {i.name for i in s.get_inputs()}


def run(sess, encs, pad):
    s, names = sess
    n = max(len(e.ids) for e in encs)
    ids = np.full((len(encs), n), pad, np.int64); mask = np.zeros_like(ids); typ = np.zeros_like(ids)
    for i, e in enumerate(encs):
        k = len(e.ids); ids[i, :k] = e.ids; mask[i, :k] = 1; typ[i, :k] = e.type_ids
    feed = {"input_ids": ids, "attention_mask": mask, "token_type_ids": typ}
    return s.run(None, {k: v for k, v in feed.items() if k in names})[0]


def unit(x): return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


bge = session("bge"); btok = Tokenizer.from_file(str(W / "m/bge/tokenizer.json"))
import onnx
g = onnx.load(str(W / "m/bge/model.onnx")).graph
VOC = next(onnx.numpy_helper.to_array(t) for t in g.initializer if "word_embeddings.weight" in t.name)


def encode(texts, cap):
    """Je Text: (CLS 384, Kontext-Token n x 384, Token-IDs). CLS und SEP zaehlen nicht als Token."""
    btok.enable_truncation(cap); encs = btok.encode_batch(texts); out = [None] * len(texts)
    order = sorted(range(len(texts)), key=lambda i: len(encs[i].ids))
    for a in range(0, len(order), 32):
        ix = order[a:a + 32]; h = run(bge, [encs[i] for i in ix], 0)
        for r, i in enumerate(ix):
            n = len(encs[i].ids)
            out[i] = (unit(h[r, 0]), unit(h[r, 1:n - 1]), np.array(encs[i].ids[1:n - 1]))
    return out


def cross(name, pad, pairs):
    sess = session(name); t = Tokenizer.from_file(str(W / f"m/{name}/tokenizer.json"))
    t.enable_truncation(320)
    encs = t.encode_batch(pairs); order = sorted(range(len(pairs)), key=lambda i: len(encs[i].ids))
    out = np.zeros(len(pairs), np.float32)
    for a in range(0, len(order), 16):
        ix = order[a:a + 16]; out[ix] = run(sess, [encs[i] for i in ix], pad).reshape(len(ix), -1)[:, 0]
    return out


def latency(name, pad, pairs, threads):
    """100 Paare in Stapeln zu 10, Median aus 3 Laeufen, inklusive Tokenisierung."""
    sess = session(name, threads); t = Tokenizer.from_file(str(W / f"m/{name}/tokenizer.json"))
    t.enable_truncation(320); ms = []
    for _ in range(3):
        z = time.perf_counter()
        for a in range(0, 100, 10): run(sess, t.encode_batch(pairs[a:a + 10]), pad)
        ms.append((time.perf_counter() - z) * 1e3)
    return sorted(ms)[1]


def pca(x):
    mu = x.mean(0); _, v = np.linalg.eigh(np.cov((x - mu).T)); return mu, v[:, ::-1][:, :P]


def write(path, groups, pc, ps, idf):
    """groups: (query, [(doc, label, ce6, m3)])"""
    def rec(f, e):
        cls, ctx, ids = e; f.write(struct.pack("<I", len(ids))); f.write(cls.astype("<f4").tobytes())
        f.write(unit((ctx - pc[0]) @ pc[1]).astype("<f4").tobytes())
        f.write(unit((VOC[ids] - ps[0]) @ ps[1]).astype("<f4").tobytes()); f.write(idf[ids].astype("<f4").tobytes())
    with open(path, "wb") as f:
        f.write(b"JEV2" + struct.pack("<III", 384, P, len(groups)))
        for q, cands in groups:
            rec(f, q); f.write(struct.pack("<I", len(cands)))
            for d, label, a, b in cands:
                full = float((q[1] @ d[1].T).max(1).mean())
                f.write(struct.pack("<Ifff", label, a, b, full)); rec(f, d)


hp = pq.read_table(W / "data/hotpot.parquet").to_pylist()
hp = [r for r in hp if len(r["context"]["title"]) == 10][:HOTPOT_DEV + HOTPOT_TEST]
qs = [r["question"] for r in hp]
ds = [t + ". " + "".join(s) for r in hp for t, s in zip(r["context"]["title"], r["context"]["sentences"])]
gold = [int(t in set(r["supporting_facts"]["title"])) for r in hp for t in r["context"]["title"]]

# Verweise: Bit j in Zeile i heisst "Text i nennt den Titel von Text j" (ohne Klammerzusatz).
with open(W / "links.bin", "wb") as f:
    for r in hp:
        names = [re.sub(r"\s*\(.*\)$", "", t).lower() for t in r["context"]["title"]]
        texts = ["".join(s).lower() for s in r["context"]["sentences"]]
        for i, x in enumerate(texts):
            hit = [j for j, n in enumerate(names) if j != i and n != names[i] and re.search(rf"\b{re.escape(n)}\b", x)]
            f.write(struct.pack("<I", sum(1 << j for j in hit)))
pw = pq.read_table(W / "data/paws-dev.parquet").to_pylist()[:PAWS_DEV] + pq.read_table(W / "data/paws-test.parquet").to_pylist()[:PAWS_TEST]

Q, D = encode(qs, Q_MAX), encode(ds, DOC_MAX)
dev = D[:HOTPOT_DEV * 10]                     # PCA und IDF sehen nur den Einstellteil
pc = pca(np.concatenate([e[1] for e in dev])[::3])
df = np.zeros(len(VOC))
for e in dev: df[np.unique(e[2])] += 1
idf = np.log(1 + (len(dev) - df + .5) / (df + .5)); ps = pca(VOC)
pairs = [(qs[i // 10], ds[i]) for i in range(len(ds))]
pp = [(r["sentence1"], r["sentence2"]) for r in pw]
lat = {f"{n}_t{t}": latency(n, p, pairs, t) for n, p in (("ce6", 0), ("m3", 1)) for t in (1, 4)}
lat["mittlere_dokumenttoken"] = float(np.mean([len(e[2]) for e in D]))
(W / "latenz.json").write_text(json.dumps(lat)); print(lat, flush=True)
h = [cross("ce6", 0, pairs), cross("m3", 1, pairs)]
write(W / "hotpot.bin", [(Q[i], [(D[j], gold[j], h[0][j], h[1][j]) for j in range(i * 10, i * 10 + 10)]) for i in range(len(qs))], pc, ps, idf)
print("hotpot fertig", flush=True)
c = [cross("ce6", 0, pp), cross("m3", 1, pp)]
A, B = encode([p[0] for p in pp], 96), encode([p[1] for p in pp], 96)
write(W / "paws.bin", [(A[i], [(B[i], int(pw[i]["label"]), c[0][i], c[1][i])]) for i in range(len(pp))], pc, ps, idf)
print("paws fertig", flush=True)
