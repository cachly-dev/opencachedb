# opencachedb-query

DuckDB views and a small CLI for openCacheDB Parquet snapshots. Runs offline on a copy of the data, so it
puts no load on the live search. The only dependency is `duckdb`.

```bash
pip install ./tools/opencachedb
```

```bash
opencachedb-query demo --generate-demo
```

```bash
opencachedb-query demo --verify-manifest --format markdown --out report.md
```

The demo data is invented and reproducible: the same seed and DuckDB version give the same files.

To read one tenant's live `usage_events`, use `TenantScope` from Python (`pip install "./tools/opencachedb[scope]"`):
[ISOLATION.md](ISOLATION.md) has the rules, [bench/README.md](bench/README.md) the measurements.

## Views

| View | Question |
|---|---|
| `v_team_roi` | Which lessons prevent the most errors and save the most tokens, after the tokens they cost? |
| `v_agent_brier_reputation` | How well calibrated is each agent, per model and error class? |
| `v_stale_and_conflict_audit` | How many conflicts were open and how many facts had expired, day by day? |
| `v_cache_cost_hotspots` | Which queries cost most, how often do they miss, and what are p50, p95 and p99? |
| `v_cache_miss_windows` | In which periods did a cache miss most? |

**`v_team_roi` and `v_cache_cost_hotspots` have no real data source yet.** They need `usage_events.parquet`, one row
per query, recall or credit. The exporter does not write it, because cortex-rs only keeps cache counters. Until
then both views are empty and the report says why. The demo data contains such events.

What the numbers do not say:

- **ROI:** agents report prevented errors and tokens themselves. This is not a controlled measurement.
- **Reputation:** agents are principal numbers and models are family numbers; the ledger stores no names.
  `ledger_brier` and `reputation_weight` come from `cortex-epistemic`. `brier` is recomputed from the exported
  votes and the latest proof or refutation, so it can differ from the ledger, which scores the first result.
- **Audit:** conflicts follow the rule of `temporal-dag`: the strongest role wins, equal roles stay in conflict.
  It shows the state at the end of each day; a conflict that opens and closes within a day does not appear.
- **Cost:** percentiles per query are exact, but p99 of 20 requests is simply the slowest one.
- **Miss windows:** the daemon counts per tenant. The L1 cache itself is shared, so another tenant can evict an entry
  and turn a later request of this tenant into a miss. `entries` and `bytes` are NULL for that reason.

## CLI

| Option | Effect |
|---|---|
| `--verify-manifest` | Checks SHA-256, size, row count and tenant. Alone, it only checks; with a report option, it checks first. |
| `--view NAME` | Only this view. Repeatable. |
| `--format markdown\|json`, `--out FILE` | Report format and target. |
| `--limit N` | Rows per view, 20 by default. Cut-off views say so. |
| `--as-of TIME` | Reference time of the audit. Default: the time of the snapshot. |
| `--lesson-time-unit s\|ms` | Unit of the times in `lessons.parquet`. cortex-store leaves it to its caller. |
| `--save-db FILE` | Also writes tables and views to a new DuckDB file, for SQL and BI tools. |
| `--generate-demo`, `--seed N` | Writes a demo snapshot into an empty or new folder. |

Exit codes: `0` ok, `1` error or damaged snapshot, `2` wrong usage.
Checksums reveal damage, not forgery: whoever replaces data and manifest together goes unnoticed.

## Own SQL

```bash
opencachedb-query demo --save-db demo.duckdb --out report.md
```

```bash
duckdb demo.duckdb "SELECT * FROM v_agent_brier_reputation WHERE established"
```

## Point reads, updates and deletes

`opencachedb.store.Store` keeps keyed rows: `get`, `put` and `delete` by tenant and record id, plus SQL over the last version of
each row. It needs the Rust module:

```bash
pip install ./cortex-rs/crates/opencachedb-py
```

```python
from opencachedb.store import Store

with Store("/data") as store:
    store.put("team-a", "r1", {"ts_ms": 1, "event": "query", "latency_us": 900})
    store.get("team-a", "r1")
    store.delete("team-a", "r1")
    with store.scope("team-a") as scope:
        scope.query("SELECT count(*) FROM records")
```

Medians of 3 runs, all six systems under the same compiled Rust program. For Valkey and Redis each cell shows the better of 1 and 3
I/O threads. The three servers pay for a socket, the three libraries do not; RocksDB is the like-for-like opponent.

| 1,000,000 rows | openCacheDB | RocksDB | Valkey | Redis | DuckDB | PostgreSQL |
|---|---:|---:|---:|---:|---:|---:|
| *runs* | *in process* | *in process* | *Unix socket* | *Unix socket* | *in process* | *Unix socket* |
| Point read p50, ms | **0.0005** | 0.0024 | 0.0361 | 0.0346 | 1.6957 | 0.0561 |
| Point reads/s, 8 clients | **5,180,594** | 1,354,197 | 96,982 | 68,457 | 2,089 | 163,435 |
| Rows/s, 100 keys per read, 8 clients | **4,520,544** | 1,644,504 | 1,557,883 | 2,342,581 | 21,843 | 621,783 |
| Upserts/s, 8 clients, fsync | 21,456 | 26,251 | 22,016 | **39,027** | 744 | 20,139 |
| same, weaker durability | – | **279,984** | 92,395 | 68,575 | – | 63,058 |
| Rows/s, 100 rows per upsert, 8 clients, fsync | 673,638 | 581,259 | 560,020 | **673,896** | 9,244 | 195,965 |
| Package of 1,000 sent to visible p50, ms | 1.12 | **0.97** | 1.50 | 1.60 | 8.16 | 6.46 |
| Writing, 4 writers, rows/s | 1,328,039 | **1,964,559** | 769,408 | 879,972 | 320,256 | 597,372 |
| Peak memory while writing, client + server, MiB | 387 | **307** | 310 | 311 | 435 | 512 |
| Memory while reading, client + server, MiB | 130 | **70** | 109 | 114 | 86 | 354 |
| Disk, MB | **12.8** | 22.8 | 42.4 | 42.4 | 85.7 | 188.5 |
| SQL over one tenant p50, ms | 58.2, compacted 4.9 | – | – | – | **4.0** | 20.6 |

Version 0.5 writes about 1.9 times as fast with 4 or more concurrent writers, measured on another machine:
[`bench/V05.md`](bench/V05.md). The table above is older; its results, method and limits: [`bench/POINT.md`](bench/POINT.md). ClickBench queries and YCSB A and C
with version 0.4: [`bench/CLICKBENCH_YCSB.md`](bench/CLICKBENCH_YCSB.md). Isolation rules: [`ISOLATION.md`](ISOLATION.md).
Design and memory budget: [`opencachedb-hot`](../../cortex-rs/crates/opencachedb-hot/README.md).

## Snapshot format

The format is the one of `cortex-rs/crates/opencachedb-export`: a folder with `opencachedb.manifest.json`
(`format_version` 2, which adds a CRC32C over the manifest itself; version 1 stays readable) and up to one Parquet file per table. `sql/00_schema.sql` lists the columns the views read.
New columns in the export are ignored, missing ones are an error.

## Tests

```bash
cd tools/opencachedb && pip install -e ".[dev]" && python -m pytest
```
