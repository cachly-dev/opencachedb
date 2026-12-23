#!/usr/bin/env python3
"""Zählt die Token jedes Textes einer `--dump-texts`-Datei mit cl100k_base (GPT-4-Tokenizer)
und schreibt die Tabelle für `cortex-realbench public --token-counts FILE`.

    python3 -I count_tokens.py texts.json cl100k/tokenizer.json tokens.json

`tokenizer.json`: https://huggingface.co/Xenova/gpt-4/resolve/main/tokenizer.json
(cl100k_base im Hugging-Face-Format; `tokenizers==0.22.1`).
"""
import json, sys
from tokenizers import Tokenizer

texts = json.load(open(sys.argv[1], encoding="utf-8"))
tok = Tokenizer.from_file(sys.argv[2])
counts = {}
for i in range(0, len(texts), 1024):
    batch = texts[i:i + 1024]
    for t, e in zip(batch, tok.encode_batch(batch, add_special_tokens=False)):
        counts[t] = len(e.ids)
json.dump(counts, open(sys.argv[3], "w", encoding="utf-8"), ensure_ascii=False)
print(len(counts), "Texte,", sum(counts.values()), "Token")
