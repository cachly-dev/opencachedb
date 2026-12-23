#!/usr/bin/env python3
"""Markdown-Tabellen aus lernkurve.json: python3 -I lernkurve_tabellen.py lernkurve.json > tabellen.md"""
import json, sys

d = json.load(open(sys.argv[1], encoding="utf-8"))
z = lambda x, v="": f"{x:{v}.1f}".replace(".", ",")
ci = lambda p: f"{z(p['mean'])} [{z(p['ci95'][0])}; {z(p['ci95'][1])}]"
dv = lambda p: f"{z(p['mean'], '+')} [{z(p['ci95'][0], '+')}; {z(p['ci95'][1], '+')}]"
FB = {"clean": "sauber", "wrong_10": "10 % falsch", "wrong_20": "20 % falsch", "partial_top5": "nur Top 5 gesehen",
      "clean_unguarded": "sauber, ohne Wächter", "wrong_20_unguarded": "20 % falsch, ohne Wächter"}
KOPF = d["checkpoints"]
ARME = (("Ben v1", "ben_v1"), ("Fusion v1.0", "fusion_v1"), ("Ben v2.0", "ben_v2"))


def tabelle(kopf, zeilen):
    print("| " + " | ".join(kopf) + " |\n|---|" + "---:|" * (len(kopf) - 1))
    for r in zeilen:
        print("| " + " | ".join(r) + " |")
    print()


def reihe(kurve, f):
    p = kurve["points"]
    return [f(p[i]) if i < len(p) else "–" for i in range(len(KOPF))]


def n(x):
    return "nicht erreicht" if x is None else str(x)


for u in d["use_cases"]:
    print(f"## {u['title']}\n")
    print(f"{u['eval_queries']} Auswertungsfragen, {u['gold_in_pool_percent']} % der Belege im Pool.\n".replace(".", ",", 1))
    unter = u["datasets"] if len(u["datasets"]) > 1 else []
    neu = "unseen_documents_only" in u["frozen"][0]
    tabelle(["Eingefroren", "nDCG@10"] + unter + (["nur neue Belege"] if neu else []),
            [[f["model_title"], ci(f["ndcg10"])] + [ci(f[s]) for s in unter] + ([ci(f["unseen_documents_only"])] if neu else [])
             for f in u["frozen"]])
    sauber = [c for c in u["curves"] if c["feedback"] == "clean"]
    print("**nDCG@10 nach N Updates, saubere Rückmeldung**\n")
    tabelle(["N"] + [c["model_title"] for c in sauber],
            [[str(k)] + [ci(c["points"][i]["ndcg10"]) if i < len(c["points"]) else "–" for c in sauber] for i, k in enumerate(KOPF)])
    print("**Gewinn durch das Lernen: Abstand zu N = 0**\n")
    tabelle(["N"] + [c["model_title"] for c in sauber],
            [[str(k)] + [dv(c["points"][i]["delta_vs_cold"]) if i < len(c["points"]) else "–" for c in sauber]
             for i, k in enumerate(KOPF) if k])
    print("**Abstand zu bge-reranker-v2-m3 (568M)**\n")
    tabelle(["N"] + [c["model_title"] for c in sauber],
            [[str(k)] + [dv(c["points"][i]["delta_vs_bge_reranker"]) if i < len(c["points"]) else "–" for c in sauber]
             for i, k in enumerate(KOPF)])
    for s in unter:
        print(f"**Nur {s}: Abstand zu bge-reranker-v2-m3**\n")
        tabelle(["N = 1000 gegen N = 0"] + [c["model_title"] for c in sauber],
                [[s] + [dv(c["points"][-1][s]["delta_vs_cold"]) for c in sauber]])
        tabelle(["N"] + [c["model_title"] for c in sauber],
                [[str(k)] + [dv(c["points"][i][s]["delta_vs_bge_reranker"]) if i < len(c["points"]) else "–" for c in sauber]
                 for i, k in enumerate(KOPF)])
    if "untuned_conversations_only" in u["frozen"][0]:
        print("**Nur Gespräche, auf denen v2.0 nicht eingestellt wurde: Abstand zu bge-reranker-v2-m3**\n")
        tabelle(["N"] + [c["model_title"] for c in sauber],
                [[str(k)] + [dv(c["points"][i]["untuned_conversations_only"]["delta_vs_bge_reranker"]) if i < len(c["points"]) else "–" for c in sauber]
                 for i, k in enumerate(KOPF)])
    if neu:
        print(f"**Nur die {u['eval_queries_unseen_documents']} Fragen, deren Beleg im Strom nie Beleg war: Gewinn gegen N = 0**\n")
        tabelle(["N"] + [c["model_title"] for c in sauber],
                [[str(k)] + [dv(c["points"][i]["unseen_documents_only"]["delta_vs_cold"]) if i < len(c["points"]) else "–" for c in sauber]
                 for i, k in enumerate(KOPF)])
    print("**Schnittpunkt mit dem 568M-Modell**\n")
    tabelle(["Modell, Rückmeldung", "Mittel vorn ab N", "gesichert vorn ab N", "Rollbacks / Ströme"],
            [[f"{c['model_title']}, {FB[c['feedback']]}", n(c["crossover_vs_bge_reranker"]["mean_above_from"]),
              n(c["crossover_vs_bge_reranker"]["ci95_above_from"]), f"{c['rollbacks_total']} / {c['streams']}"] for c in u["curves"]])
    print("**Falsche und unvollständige Rückmeldung: nDCG@10, Mittel**\n")
    haupt = [c for c in u["curves"] if "no_target" not in c["model"]]
    tabelle(["Modell, Rückmeldung"] + [str(k) for k in KOPF],
            [[f"{c['model_title']}, {FB[c['feedback']]}"] + reihe(c, lambda p: z(p["ndcg10"]["mean"])) for c in haupt])
    gestoert = [c for c in haupt if "delta_vs_clean_feedback" in c["points"][0]]
    print("**Schaden durch falsche oder unvollständige Rückmeldung: Abstand zum selben Strom ohne Störung**\n")
    tabelle(["Modell, Rückmeldung", "N = 25", "N = 100", "N = 1000"],
            [[f"{c['model_title']}, {FB[c['feedback']]}"] + [dv(c["points"][i]["delta_vs_clean_feedback"]) if i < len(c["points"]) else "–"
                                                            for i in (KOPF.index(25), KOPF.index(100), KOPF.index(1000))] for c in gestoert])
    print("**Abstand zum Kosinus von bge-small allein (33M)**\n")
    tabelle(["N"] + [c["model_title"] for c in sauber],
            [[str(k)] + [dv(c["points"][i]["delta_vs_bge_small_cosine"]) if i < len(c["points"]) else "–" for c in sauber]
             for i, k in enumerate(KOPF) if k in (0, 100, 1000)])
    print("Gestellte Fragen je Haltepunkt, saubere Rückmeldung: "
          + "; ".join(f"{c['model_title']} " + " / ".join(reihe(c, lambda p: f"{p['queries_asked_mean']:.0f}")) for c in sauber) + ".\n")

print("## Zeit und Speicher\n")
k = d["cost"]
tabelle(["Update, ein Thread", "p50 µs", "p99 µs", "Pool neu ordnen p50 / p99 µs", "gemessene Updates"],
        [[f"{t}, {u['title']}", z(x["update_us_p50"]), z(x["update_us_p99"]),
          f"{z(x['rescore_pool_us_p50'])} / {z(x['rescore_pool_us_p99'])}", str(x["updates_timed"])]
         for t, m in ARME
         for u in d["use_cases"] for x in [k[m]["by_use_case"][u["key"]]]])
tabelle(["Speicher je Mandant", "Zustand, Bytes", "Zuwachs des Prozesses, Bytes"],
        [[t, str(k[m]["state_bytes_per_tenant"]), f"{k[m]['rss_bytes_per_tenant_measured']:.0f}"]
         for t, m in ARME])
