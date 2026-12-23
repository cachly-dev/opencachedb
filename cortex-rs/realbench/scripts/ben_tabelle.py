#!/usr/bin/env python3
"""Tabellen aus den Laeufen von `cortex-realbench ben-fusion ... --lauf k --json lauf-k.json`.

  python3 -I ben_tabelle.py lauf-1.json lauf-2.json lauf-3.json

nDCG@10 in Punkten: Mittel der Laeufe und Spanne. Differenzen je Frage gepaart, ueber die Laeufe gemittelt, dann
Bootstrap ueber Gespraeche (Chat) bzw. Fragen, 95 %.
"""
import json, random, sys

laeufe = [{(a["ds"], a["arm"]): a for a in json.load(open(p))} for p in sys.argv[1:]]
ds = list(dict.fromkeys(k[0] for k in laeufe[0]))
arme = list(dict.fromkeys(k[1] for k in laeufe[0]))
M = 4
schnitt = lambda v: sum(v) / len(v)
wert = lambda l, d, a: 100 * schnitt([q[M] for q in l[d, a]["q"]])
kopf = "| " + " | ".join(ds)
print("| Verfahren", kopf, "| Mittel |\n|---|" + "---:|" * (len(ds) + 1))
for a in arme:
    z = []
    for d in ds:
        w = [wert(l, d, a) for l in laeufe]
        z.append(f"{schnitt(w):.1f} ({min(w):.1f}–{max(w):.1f})")
    print("|", a, "|", " | ".join(z), f"| {schnitt([wert(l, d, a) for l in laeufe for d in ds]):.1f} |")


def differenz(d, a, b):
    n = len(laeufe[0][d, a]["q"])
    je = [100 * schnitt([l[d, b]["q"][i][M] - l[d, a]["q"][i][M] for l in laeufe]) for i in range(n)]
    gruppen = {}
    for c, v in zip(laeufe[0][d, a]["cluster"], je):
        gruppen.setdefault(c, []).append(v)
    g, r = [(sum(v), len(v)) for v in gruppen.values()], random.Random(42)
    zug = []
    for _ in range(4000):
        s = r.choices(g, k=len(g))
        zug.append(sum(x for x, _ in s) / sum(y for _, y in s))
    zug.sort()
    return f"{schnitt(je):+.1f} [{zug[100]:+.1f}, {zug[3899]:+.1f}]"


print("\n| Vergleich", kopf, "|\n|---|" + "---:|" * len(ds))
paare = [(f"v1.0 {s}", f"v2.0 {s}") for s in ("kalt", "nach 5", "nach 10", "nach 50", "nach 200")]
paare += [("v2.0 kalt", f"v2.0 nach {n}") for n in (5, 10, 200)]
paare += [("Ablation: v2.0 ohne Lehrer, kalt", "v2.0 kalt"), ("v2.0 kalt", "Ablation: v2.0 mit Teilen, kalt"),
          ("v2.0 kalt", "Ablation: v2.0 mit Token, kalt"), ("v2.0 nach 10", "Ablation: v2.0 mit Rand 1, nach 10")]
for a, b in paare:
    print("|", a, "→", b, "|", " | ".join(differenz(d, a, b) for d in ds), "|")
print("\nUpdates im letzten Schritt je Lauf:", {d: [l[d, "v2.0 nach 200"]["updates"] for l in laeufe] for d in ds})
