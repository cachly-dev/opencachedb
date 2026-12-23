#!/usr/bin/env python3
"""Führt drei `cortex-realbench public --json`-Läufe zusammen und prüft den Determinismus.

    python3 -I aggregate_runs.py run1.json run2.json run3.json > tabelle.md

Qualität: bei bitgleichen Läufen der eine Wert, sonst Median (Minimum–Maximum).
Latenz: Median der drei Läufe für p50 und p99.
"""
import json, statistics, sys

runs = [json.load(open(f, encoding="utf-8")) for f in sys.argv[1:]]
assert len(runs) >= 2, "mindestens zwei Läufe"


def cell(vals):
    med = statistics.median(vals)
    if max(vals) - min(vals) < 1e-12:
        return f"{med:.3f}"
    return f"{med:.3f} ({min(vals):.3f}–{max(vals):.3f})"


for di, ds in enumerate(runs[0]):
    print(f"### {ds['dataset']} (n = {ds['n']} Fragen, {ds['units']} Einheiten, Split `{ds['split']}`)\n")
    print("| System | Recall@3 | Hit@1 | MRR@10 | Token (Top-3) | p50 ms | p99 ms | Läufe bitgleich |")
    print("|---|---:|---:|---:|---:|---:|---:|---|")
    for ri, row in enumerate(ds["rows"]):
        rs = [r[di]["rows"][ri] for r in runs]
        assert all(r["system"] == row["system"] for r in rs)
        q = lambda k: [r["quality"][k] for r in rs]
        hashes = {r["rank_hash"] for r in rs}
        same = "ja" if len(hashes) == 1 else f"nein ({len(hashes)} verschiedene Rangfolgen)"
        print(f"| {row['system']} | {cell(q('recall3'))} | {cell(q('hit1'))} | {cell(q('mrr10'))} | "
              f"{statistics.median(r['tokens_top3'] for r in rs):.0f} | "
              f"{statistics.median(r['latency']['p50_ms'] for r in rs):.3f} | "
              f"{statistics.median(r['latency']['p99_ms'] for r in rs):.3f} | {same} |")
    print(f"\nGanzer Heuhaufen im Kontext: Ø {ds['full_context_tokens']:.0f} Token je Frage.\n")
    cats = list(ds["rows"][0]["by_cat"].keys())
    print("| Recall@3 je Kategorie (n) | " + " | ".join(r["system"] for r in ds["rows"]) + " |")
    print("|---|" + "---:|" * len(ds["rows"]))
    for c in cats:
        n = ds["rows"][0]["by_cat"][c][0]
        vals = [cell([r[di]["rows"][ri]["by_cat"][c][1] for r in runs]) for ri in range(len(ds["rows"]))]
        print(f"| {c} ({n}) | " + " | ".join(vals) + " |")
    print()
