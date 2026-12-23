"""Bettet alle Texte einer `--dump-texts`-Datei mit einem sentence-transformers-Modell ein und schreibt
den Cache für `cortex-realbench semantic --embedder cache:FILE` (offline, bitgleich wiederholbar).

    python3 embed_st.py texts.json BAAI/bge-small-en-v1.5 cache.json
"""
import json, sys
from sentence_transformers import SentenceTransformer
texts = json.load(open(sys.argv[1])); model_name = sys.argv[2]
m = SentenceTransformer(model_name, device="cpu")
m.max_seq_length = 256
# Fragen bekommen bei bge das Abfrage-Präfix NICHT hier: gleiche Einbettung für Text egal ob Frage/Beitrag (Cache ist je Text).
v = m.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
json.dump({"model": model_name + "@st", "dim": int(v.shape[1]), "items": [[t, [float(x) for x in r]] for t, r in zip(texts, v)]}, open(sys.argv[3], "w"))
print(len(texts), v.shape)
