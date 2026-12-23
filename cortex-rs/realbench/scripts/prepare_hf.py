#!/usr/bin/env python3
"""Wandelt die ORIGINAL-Dateien von Hugging Face in je eine JSON-Datei für den Rust-Adapter.

Keine Aufgaben werden erfunden: Fragen, Belege und Verläufe stammen 1:1 aus den Dateien.

  PersonaMem v2 (bowen-upenn/PersonaMem-v2)
      benchmark/text/benchmark.csv + data/chat_history_32k/*.json
  BEAM 100K (Mohammadta/BEAM)
      data/100K-00000-of-00001.parquet   (Kategorie `event_ordering`; `beam-retrieval`: alle
      Kategorien mit `source_chat_ids`, flach als Beleg-Nachrichten)

  python3 -I prepare_hf.py personamem  <benchmark.csv> <history-dir> <out.json>
  python3 -I prepare_hf.py beam        <100K.parquet>  <out.json>
  python3 -I prepare_hf.py beam10m     <out.json> <10M-00000.parquet> [<10M-00001.parquet> ...]
      BEAM-10M (Mohammadta/BEAM-10M): nur die Nachrichten, für `cortex-realbench ingest-bench`.
      Reihenfolge: plan-1 … plan-N (numerisch), Batch, Turn, Nachricht; ids fortlaufend neu.
  python3 -I prepare_hf.py beam-retrieval <100K.parquet> <out.json>
"""
import ast, collections, csv, json, os, sys


def personamem(csv_path, hist_dir, out):
    csv.field_size_limit(10**9)
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    by = collections.OrderedDict()
    skipped = collections.Counter()
    for x in rows:
        link = os.path.basename(x["chat_history_32k_link"])
        path = os.path.join(hist_dir, link)
        if not os.path.exists(path):
            skipped["no_history"] += 1
            continue
        if link not in by:
            h = json.load(open(path, encoding="utf-8"))["chat_history"]
            by[link] = {"id": link, "persona_id": x["persona_id"], "history": [m for m in h if m["role"] != "system"], "cases": []}
        P = by[link]
        idx = {}
        for i, m in enumerate(P["history"]):
            idx.setdefault((m["role"], m["content"]), []).append(i)
        snippet = json.loads(x["related_conversation_snippet"])
        gold = sorted({i for m in snippet for i in idx.get((m["role"], m["content"]), [])})
        q = x["user_query"]
        try:
            q = ast.literal_eval(q)["content"]
        except Exception:
            skipped["query_parse"] += 1
            continue
        P["cases"].append({
            "q": q, "gold": gold, "pref_type": x["pref_type"], "who": x["who"],
            "updated": x["updated"] == "True", "preference": x["preference"],
            "prev_pref": x["prev_pref"], "topic": x["topic_query"],
        })
    json.dump(list(by.values()), open(out, "w"), ensure_ascii=False)
    print(f"{len(by)} Verläufe, {sum(len(p['cases']) for p in by.values())} Anfragen, übersprungen: {dict(skipped)}")


def beam(parquet, out):
    import pyarrow.parquet as pq
    res = []
    for r in pq.read_table(parquet).to_pylist():
        msgs = [m for b in r["chat"] for m in b]
        byid = {m["id"]: m for m in msgs}
        qs = ast.literal_eval(r["probing_questions"]).get("event_ordering", [])
        # Eine Erwähnung kann mehrere Nachrichten umfassen (verschachtelte Liste).
        grp = lambda q: [i if isinstance(i, list) else [i] for i in q["source_chat_ids"]]
        res.append({
            "id": str(r["conversation_id"]),
            "messages": [{"id": m["id"], "role": m["role"], "content": m["content"], "time_anchor": m.get("time_anchor")} for m in msgs],
            "questions": [{
                "question": q["question"], "mentions": grp(q),
                "rubric": q.get("rubric", []), "ordering_tested": q.get("ordering_tested", []),
                "total_mentions": q.get("total_mentions"), "difficulty": q.get("difficulty"),
            } for q in qs if all(i in byid for g in grp(q) for i in g)],
        })
    json.dump(res, open(out, "w"), ensure_ascii=False)
    print(f"{len(res)} Gespräche, {sum(len(c['questions']) for c in res)} event_ordering-Fragen")


def beam10m(out, parquets):
    import pyarrow.parquet as pq
    res = []
    for path in parquets:
        f = pq.ParquetFile(path)
        for g in range(f.num_row_groups):
            for r in f.read_row_group(g, columns=["conversation_id", "chat"]).to_pylist():
                msgs = []
                for block in r["chat"]:
                    for plan in sorted((k for k in block if block[k]), key=lambda k: int(k.split("-")[1])):
                        for batch in block[plan]:
                            for turn in batch["turns"]:
                                for m in turn:
                                    msgs.append({"id": len(msgs), "role": m["role"], "content": m["content"]})
                res.append({"id": str(r["conversation_id"]), "messages": msgs, "questions": []})
    json.dump(res, open(out, "w"), ensure_ascii=False)
    print(f"{len(res)} Gespräche, {sum(len(c['messages']) for c in res)} Nachrichten")


def beam_retrieval(parquet, out):
    """Alle Fragekategorien mit Beleg-Nachrichten (`source_chat_ids`), flach. `abstention` hat keine."""
    import pyarrow.parquet as pq
    # Listen, verschachtelte Listen oder Dicts (`first_statement`/`second_statement`,
    # `original_info`/`updated_info`, ...): alle genannten Nachrichten sind Beleg.
    def flat(x):
        if isinstance(x, dict):
            return [j for v in x.values() for j in flat(v)]
        if isinstance(x, list):
            return [j for v in x for j in flat(v)]
        return [x]
    res, skipped = [], collections.Counter()
    for r in pq.read_table(parquet).to_pylist():
        msgs = [m for b in r["chat"] for m in b]
        byid = {m["id"]: m for m in msgs}
        cases = []
        for cat, qs in sorted(ast.literal_eval(r["probing_questions"]).items()):
            for q in qs:
                gold = sorted(set(flat(q.get("source_chat_ids") or [])))
                if not gold:
                    skipped[cat] += 1
                    continue
                if not all(i in byid for i in gold):
                    skipped["unknown_id"] += 1
                    continue
                cases.append({"q": q["question"], "cat": cat, "gold": gold})
        res.append({"id": str(r["conversation_id"]),
                    "messages": [{"id": m["id"], "role": m["role"], "content": m["content"]} for m in msgs],
                    "cases": cases})
    json.dump(res, open(out, "w"), ensure_ascii=False)
    print(f"{len(res)} Gespräche, {sum(len(c['cases']) for c in res)} Fragen mit Beleg, übersprungen: {dict(skipped)}")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["personamem"]:
        personamem(*a[1:4])
    elif a[:1] == ["beam-retrieval"]:
        beam_retrieval(*a[1:3])
    elif a[:1] == ["beam"]:
        beam(*a[1:3])
    elif a[:1] == ["beam10m"] and len(a) >= 3:
        beam10m(a[1], a[2:])
    else:
        sys.exit(__doc__)
