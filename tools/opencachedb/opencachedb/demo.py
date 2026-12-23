"""Reproducible demo snapshot. All numbers are invented; they show the format, not a result."""

from __future__ import annotations

import datetime as dt
import json
import math
import random
import tempfile
from pathlib import Path
from typing import Any

import duckdb

from .manifest import FORMAT_VERSION, MANIFEST, TABLES, seal, sha256

TENANT = "demo-team"
CREATED = dt.datetime(2026, 12, 1, 12, 0, 0, tzinfo=dt.timezone.utc)
DAYS = 60

# Column types as cortex-rs/crates/opencachedb-export writes them.
SCHEMAS = {
    "lessons": {
        "tenant_id": "VARCHAR", "row_id": "UBIGINT", "key": "VARCHAR", "valid_from": "BIGINT",
        "valid_until": "BIGINT", "recorded_at": "BIGINT", "superseded_by": "UBIGINT", "content_sha256": "BLOB",
        "payload_bytes": "UINTEGER", "payload": "VARCHAR",
    },
    "temporal_edges": {
        "tenant_id": "VARCHAR", "src_id": "UINTEGER", "src": "VARCHAR", "dst_id": "UINTEGER", "dst": "VARCHAR",
        "scope": "VARCHAR", "predicate": "VARCHAR", "value": "VARCHAR", "relation_id": "USMALLINT",
        "evidence_id": "UINTEGER", "valid_from": "BIGINT", "valid_until": "BIGINT", "event_time": "BIGINT",
        "ingest_time": "BIGINT", "role": "VARCHAR", "confidence": "FLOAT", "contested": "BOOLEAN",
        "enabled": "BOOLEAN", "source": "VARCHAR",
    },
    "claims_and_reputation": {
        "tenant_id": "VARCHAR", "claim_id": "BLOB", "domain": "VARCHAR", "owner_principal": "UINTEGER",
        "tier": "VARCHAR", "last_proof": "BIGINT", "last_refute": "BIGINT", "last_support": "BIGINT",
        "peer_groups": "UINTEGER", "peer_families": "UINTEGER", "peer_echoes": "UINTEGER",
        "peer_net_weight": "DOUBLE", "voter_principal": "UINTEGER", "voter_family": "USMALLINT",
        "vote_pro": "BOOLEAN", "vote_confidence": "DOUBLE", "vote_independent": "BOOLEAN", "voter_brier": "DOUBLE",
        "voter_weight": "DOUBLE", "voter_established": "BOOLEAN",
    },
    "cache_telemetry": {
        "tenant_id": "VARCHAR", "observed_at_ms": "UBIGINT", "cache": "VARCHAR", "hits": "UBIGINT",
        "misses": "UBIGINT", "inserts": "UBIGINT", "evictions": "UBIGINT", "invalidations": "UBIGINT",
        "entries": "UBIGINT", "bytes": "UBIGINT",
    },
    "usage_events": {
        "tenant_id": "VARCHAR", "ts_ms": "BIGINT", "event": "VARCHAR", "query_hash": "VARCHAR", "hit": "BOOLEAN",
        "latency_us": "UBIGINT", "cost_tokens": "UBIGINT", "lesson_row_id": "UBIGINT", "injected_tokens": "UBIGINT",
        "prevented_tokens": "UBIGINT", "prevented_error": "BOOLEAN",
    },
}

Rows = dict[str, list[dict[str, Any]]]


def write_snapshot(root: Path, rows: Rows, tenant: str = TENANT, created: dt.datetime = CREATED) -> None:
    """Write one Parquet file per given table, then the manifest. The same rows give the same bytes."""
    root.mkdir(parents=True, exist_ok=True)
    entries = []
    with duckdb.connect() as con, tempfile.TemporaryDirectory() as tmp:
        con.execute("SET threads = 1")  # Fixed row order and row groups.
        for table in (t for t in TABLES if t in rows):
            src, dst = Path(tmp) / "rows.ndjson", root / f"{table}.parquet"
            with src.open("w", encoding="utf-8") as f:
                for r in rows[table]:
                    f.write(json.dumps({"tenant_id": tenant, **r}, ensure_ascii=False) + "\n")
            con.read_json(str(src), format="newline_delimited", columns=SCHEMAS[table]).write_parquet(
                str(dst), compression="snappy")
            entries.append({"table": table, "path": dst.name, "rows": len(rows[table]),
                            "bytes": dst.stat().st_size, "sha256": sha256(dst), "source_version": None})
    manifest = {"format_version": FORMAT_VERSION, "tenant_id": tenant,
                "created_at_ms": int(created.timestamp() * 1000), "files": entries}
    (root / MANIFEST).write_bytes(seal(manifest))


def demo_rows(seed: int = 42, queries: int = 5000) -> Rows:
    rng = random.Random(seed)
    end = int(CREATED.timestamp())
    start = end - DAYS * 86400

    def when(lo: float = 0, hi: float = DAYS) -> int:
        return start + int(rng.uniform(lo, hi) * 86400)

    lessons: list[dict[str, Any]] = []
    for topic in ["deploy:migrations-first", "ci:line-endings", "auth:token-refresh", "db:index-lock",
                  "web:hydration", "api:retry-budget", "cache:ttl-jitter", "infra:disk-full"]:
        first, versions = when(0, 10), rng.choice([1, 1, 2])
        for v in range(versions):
            last, valid_from = v == versions - 1, first + 15 * 86400 * v
            until = valid_from + 15 * 86400 if not last else when(35, DAYS) if rng.random() < 0.4 else None
            lessons.append({"row_id": len(lessons), "key": topic, "valid_from": valid_from, "valid_until": until,
                            "recorded_at": valid_from, "superseded_by": None if last else len(lessons) + 1})

    edges: list[dict[str, Any]] = []
    for i, service in enumerate(["api", "web", "worker", "auth", "billing", "search"]):
        t, contested = when(5, 30), i % 2 == 0
        resolved = when(35, DAYS) if i == 2 else None
        for n in range(2 if contested else 1):
            node = (i + n) % 4 + 1
            edges.append({"src_id": i, "src": service, "dst_id": 10 + node, "dst": f"node-{node}", "scope": "prod",
                          "predicate": "runs_on", "value": f"node-{node}", "relation_id": 0,
                          "evidence_id": len(edges), "valid_from": t + 2 * 86400 * n,
                          "valid_until": resolved if n else None, "role": "assistant",
                          "confidence": round(rng.uniform(0.6, 1), 3), "contested": contested, "enabled": True})

    votes: list[dict[str, Any]] = []
    # (principal, model family, how often right, stated confidence)
    for principal, family, skill, stated in [(1, 1, 0.9, 0.9), (2, 1, 0.55, 0.95), (3, 2, 0.7, 0.7)]:
        for domain in ["deploy", "auth", "database"]:
            mine = []
            for _ in range(rng.randint(4, 30)):
                is_open, right, at = rng.random() < 0.1, rng.random() < skill, when()
                confidence = round(min(1, max(0, rng.gauss(stated, 0.05))), 3)
                mine.append({"claim_id": f"claim-{len(votes) + len(mine):05d}", "domain": domain,
                             "owner_principal": principal,
                             "tier": "quarantined" if is_open else "promoted_outcome" if right else "refuted",
                             "last_proof": at if right and not is_open else None,
                             "last_refute": None if right or is_open else at,
                             "voter_principal": principal, "voter_family": family, "vote_pro": True,
                             "vote_confidence": confidence, "vote_independent": True})
            # Simplified: the real ledger also looks at the latest results and at other error classes.
            errors = [(v["vote_confidence"] - (v["last_proof"] is not None)) ** 2
                      for v in mine if v["tier"] != "quarantined"]
            brier = (1 + sum(errors)) / (4 + len(errors))
            votes += [{**v, "voter_brier": brier, "voter_weight": math.exp(-4 * brier),
                       "voter_established": len(errors) >= 5} for v in mine]

    counters: list[dict[str, Any]] = []
    hits = misses = 0
    for hour in range(0, DAYS * 24 + 1, 6):
        if hour == 30 * 24:  # The process restarts once.
            hits = misses = 0
        load = rng.randint(200, 800)
        missed = int(load * (0.6 if hour % 168 == 24 else rng.uniform(0.1, 0.25)))  # One bad window a week.
        hits, misses = hits + load - missed, misses + missed
        counters.append({"observed_at_ms": (start + hour * 3600) * 1000, "cache": "l1", "hits": hits,
                         "misses": misses, "inserts": misses, "evictions": 0, "invalidations": misses // 10,
                         "entries": min(misses, 10_000), "bytes": min(misses, 10_000) * 900})

    events: list[dict[str, Any]] = []
    for _ in range(queries):
        q = min(int(rng.paretovariate(0.8)), 40)  # Few queries make up most of the traffic.
        hit = rng.random() < (0.3 if q % 5 == 2 else 0.85)
        events.append({"ts_ms": when() * 1000, "event": "query", "query_hash": f"{q * 2654435761 % 2**32:08x}",
                       "hit": hit, "latency_us": int(rng.lognormvariate(5.5 if hit else 8.5, 0.5)),
                       "cost_tokens": 0 if hit else rng.randint(200, 400) * (1 + q % 7)})
    for _ in range(queries // 10):
        row, ts = rng.choice(lessons)["row_id"], when() * 1000
        events.append({"ts_ms": ts, "event": "recall", "lesson_row_id": row, "injected_tokens": rng.randint(80, 400)})
        if rng.random() < 0.05 * (1 + row % 4):
            events.append({"ts_ms": ts + 1000, "event": "credit", "lesson_row_id": row,
                           "prevented_tokens": rng.randint(500, 6000), "prevented_error": rng.random() < 0.6})
    events.sort(key=lambda e: e["ts_ms"])
    return {"lessons": lessons, "temporal_edges": edges, "claims_and_reputation": votes,
            "cache_telemetry": counters, "usage_events": events}
