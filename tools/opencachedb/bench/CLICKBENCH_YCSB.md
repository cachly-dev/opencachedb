# Benchmark: ClickBench queries and YCSB

`bench/clickbench_ycsb.py` runs two known workloads under the compiled Rust program in [`native/`](native), without Python in
any timed path: ten queries of [ClickBench](https://github.com/ClickHouse/ClickBench) and the workloads A and C of
[YCSB](https://github.com/brianfrankcooper/YCSB). The older comparison with uniform keys is in [`POINT.md`](POINT.md).

**These are not official results and must not be compared with either project's published lists.** ClickBench ran 10 of 43
queries on 5 % of its rows and 9 of its 105 columns. YCSB ran as our own implementation, with rows of about 25 packed bytes
instead of 1,000. Compare numbers only within this page.

## Result

Medians of 3 runs, measured on 2026-12-22 on 4 shared vCPUs. openCacheDB is version 0.4 (`main` at `de27dff`).

| ClickBench, 5 million real rows | openCacheDB, scan | openCacheDB, scan, default cache | openCacheDB, files through DuckDB SQL | DuckDB | PostgreSQL |
|---|---:|---:|---:|---:|---:|
| 10 queries, warm, ms | 373 | 4,678 | 441 | **264** | 8,834 |
| Relative to the best of each query | × 1.29 | × 14.33 | × 1.80 | **× 1.10** | × 14.32 |
| CPU, s | 1.11 | 5.48 | 1.68 | **1.00** | 11.95 |
| Peak memory, MiB | 770 | 919 | **386** | 487 | 31 + 1,200 |
| Disk, MB | **87** | **87** | **87** | 179 | 755 |

RocksDB, Valkey and Redis have no query language and are not part of ClickBench here.

| YCSB, 1 million rows, 8 clients, ops/s | openCacheDB | RocksDB | Valkey | Redis | DuckDB | PostgreSQL |
|---|---:|---:|---:|---:|---:|---:|
| *runs* | *in process* | *in process* | *Unix socket* | *Unix socket* | *in process* | *Unix socket* |
| C, 100 % reads | **6,669,366** | 1,654,012 | 88,813 | 66,824 | 2,984 | 250,316 |
| A, 50 % updates, fsync | 72,923 | 70,570 | 31,098 | 42,644 | 1,279 | 33,740 |
| A, weaker durability | – | **418,695** | 92,811 | 63,971 | – | 75,694 |
| C, CPU µs per op | **0.6** | 2.4 | 40.8 | 36.6 | 1,329.8 | 15.6 |
| A with fsync, CPU µs per op | 22.1 | 22.4 | 32.9 | 48.3 | 2,683.7 | 81.0 |
| Peak memory in A, client + server, MiB | 160 | **87** | 32 + 80 | 32 + 84 | 178 | 33 + 299 |
| Disk after A, MB | **19** | 32 | 51 | 53 | 140 | 189 |

For Valkey and Redis, each cell of the first three rows is the faster of two settings, 1 or 3 I/O threads; the rows below
belong to that same setting.

**What to take from it**

- **DuckDB wins ClickBench.** At 5 million rows it needs 264 ms for all ten queries, openCacheDB's scan 373 ms, although the
  scan has two advantages described below. At 1 million rows the scan is slightly ahead, 86 against 96 ms; the two trade
  places between queries.
- **openCacheDB's scan needs a cache that holds the data.** With the default cache of 64 MiB, all queries but Q1 and Q43
  unpack every column again and take about 0.5 s each, as slow as PostgreSQL in relation to the best. The column "scan" uses 1 GiB. `Ingestor::scan` always reads
  all columns and unpacks blocks on one thread. Reading only the needed columns would probably help most.
- **Zone maps help one query of ten**, Q43, the only one with a time range: 1.8 ms against 5.2 ms in DuckDB. The others have to
  look at every row. Q2 and Q8 look for rare values, but on average every block of 16,384 rows holds about 85 of them.
- **YCSB-C: 4 times RocksDB**, its like-for-like opponent. The distance to the three servers is mostly the socket.
- **YCSB-A: a tie with RocksDB for 8 clients.** 72,923 against 70,570 ops/s is less than the spread of the runs (63,265 to 76,670
  and 52,073 to 71,010). With 1 client openCacheDB does 36,721 against 19,391.
- **Whoever may lose the last moments is faster elsewhere.** RocksDB without fsync does 5.7 times as many operations.
  openCacheDB has no such setting.
- **Version 0.4 pays off.** Against 0.3 in the same run: YCSB-A 72,923 instead of 46,933 ops/s with 8 clients and 36,721 instead
  of 18,551 with one, memory for reads 90 instead of 133 MiB. It takes about 4 MB more on disk after loading.

## What the numbers do not say

- **openCacheDB has no SQL engine in Rust.** Its ten queries are written by hand in [`native/src/hits.rs`](native/src/hits.rs),
  on top of `Ingestor::scan`. That saves the parser, the planner and general operators, and somebody has to write such code for every new
  question. The column "files through DuckDB SQL" shows what openCacheDB's users get with SQL: DuckDB reads openCacheDB's
  Parquet files. That is slower than DuckDB on its own format.
- **The scan's cache is chosen to fit.** 1 GiB is as much as PostgreSQL's `shared_buffers`. Data larger than the cache was not measured,
  except as "default cache".
- **fsync is cheap on this disk.** The file system is mounted with `nobarrier`, so a flush does not reach the device. On a disk that really flushes, YCSB-A is
  slower in all systems and the order may change.
- **In process or behind a socket.** openCacheDB, RocksDB and DuckDB are function calls here, the other three are servers that
  share the 4 cores with 8 clients.
- **Everything fits in memory.** openCacheDB must hold its whole key index there; RocksDB, DuckDB and PostgreSQL need not.
- **DuckDB is not made for YCSB** and PostgreSQL's row store is not made for ClickBench.

## Deviations from the originals

**ClickBench**

| | Original | Here |
|---|---|---|
| Rows | 99,997,497 | 5 million: the files `hits_0`, `20`, `40`, `60`, `80` of the official partitioned set; for 1 million every fifth row of them |
| Columns | 105 | the 9 that the ten queries need, because openCacheDB's schema is fixed. It holds them under its own names, and one constant column more |
| `URL` | full length | cut to 128 bytes, openCacheDB's limit for text, in all systems. `LIKE` finds only what is left |
| `UserID` | signed | without the sign bit |
| Order | by site, then time | by time, as events arrive. This helps openCacheDB, whose files are sorted by time, and DuckDB's zone maps in Q43 |
| Queries | 43 | numbers 1, 2, 3, 5, 8, 9, 16, 21, 34, 43 of `queries.sql`, chosen by us to cover counting, sums, distinct values, groups, `LIKE` and time |
| Query text | | a second sort key, so ties have one answer; Q43 without `OFFSET 1000`, with `EventTime` instead of `EventDate` |
| Warm time | best of tries 2 and 3 | median of up to 20 executions after the first (at most 5 s, at least 3) |
| First execution | caches of the system dropped | only the process is new and the operating system's cache is warm; PostgreSQL keeps running. Q2 fills openCacheDB's cache for all later queries |

"Relative to the best" is ClickBench's formula: the geometric mean of (time + 10 ms) / (best time + 10 ms).

**YCSB**

| | Original | Here |
|---|---|---|
| Key choice | scrambled Zipfian, constant 0.99 | the same generator and constants, written again in Rust; all clients share all keys |
| Row | 10 fields of 100 bytes | one `usage_events` row. openCacheDB cannot store 1,000 free bytes |
| Update | one field | the whole row, in all systems |
| Order | load, A, B, C, … | load, C, A, so that all systems read a tidy store; B, D, E and F were not run |

## Method

| | |
|---|---|
| Machine | cloud VM, 4 vCPU Xeon 2.30 GHz, 16 GB RAM, ext4 with `nobarrier` |
| Versions | DuckDB 2.0.1, PostgreSQL 16.16, RocksDB 11.8.1, Valkey 9.2.2, Redis 8.12.2 |
| Settings | as in [`POINT.md`](POINT.md#how-each-system-is-used). For ClickBench, PostgreSQL gets 4 parallel workers, 512 MB `work_mem`, no JIT and an index on `(CounterID, EventTime)`; DuckDB uses its defaults |
| Same answers | all systems must return identical rows for all queries, and identical point reads after the same updates, or the run stops |
| Order | each run starts with another system |
| YCSB cell | 5 s after 1 s of warm-up; 1 and 8 clients, each with its own connection and waiting for its answer |
| CPU | client and server processes, from `/proc`, in the measured window only |
| Memory | client: peak of the process. Server: peak of the summed PSS, sampled every 0.1 s |
| Disk | YCSB: after each cell, not compacted again. ClickBench: compacted, checkpointed or vacuumed |

YCSB was measured at commit `dbe0767`, ClickBench at `40d6219`; between them only the ClickBench part changed.

**One correction after a first full run of ClickBench:** Q43 had asked openCacheDB for `CounterID >= 62` in addition to the time range.
That matches nearly every row and copies it. Filtered by time alone, Q43 takes 1.8 instead of 60 ms at 5 million rows. ClickBench was
then measured again as a whole; the tables show only the second run.

## Run it

Needs the same as [`point.py`](POINT.md#run-it). ClickBench's files come from
`https://datasets.clickhouse.com/hits_compatible/athena_partitioned/hits_N.parquet`; without `--hits`, similar rows are generated.

```bash
python tools/opencachedb/bench/clickbench_ycsb.py --hits hits_0.parquet hits_20.parquet hits_40.parquet hits_60.parquet hits_80.parquet
```

`--only ycsb` or `--only clickbench` runs one part, `--also NAME PROGRAM` adds an `ocdb-native` built against another version of
openCacheDB, `--report FILE` prints the tables of an earlier result. Raw results: `results/2026-12-22-clickbench.json.gz` and
`results/2026-12-22-ycsb.json.gz`.

## All tables

### ClickBench queries, 1,000,000 rows, warm, ms

| Query | openCacheDB, scan | openCacheDB, scan, default cache of 64 MiB | openCacheDB, files through DuckDB SQL | DuckDB | PostgreSQL |
|---|---:|---:|---:|---:|---:|
| Q1 `COUNT(*)` | 0.0001 | 0.0001 | 0.93 | 0.39 | 16.5 |
| Q2 `COUNT(*)`, filter on a rare value | 1.59 | 133 | 4.12 | 0.86 | 23.3 |
| Q3 `SUM`, `COUNT`, `AVG` | 0.50 | 119 | 5.04 | 1.38 | 25.2 |
| Q5 `COUNT(DISTINCT UserID)` | 8.02 | 124 | 15.4 | 11.5 | 179 |
| Q8 filter, `GROUP BY` few groups | 2.26 | 121 | 4.82 | 1.23 | 22.2 |
| Q9 `COUNT(DISTINCT)` per region, top 10 | 16.4 | 133 | 19.3 | 14.6 | 805 |
| Q16 `GROUP BY UserID`, top 10 | 13.4 | 137 | 17.4 | 14.1 | 448 |
| Q21 `LIKE '%google%'` | 3.58 | 119 | 20.9 | 14.5 | 38.7 |
| Q34 `GROUP BY URL`, top 10 | 39.8 | 165 | 38.2 | 34.3 | 408 |
| Q43 two days of one site, per minute | 0.82 | 1.00 | 10.2 | 2.60 | 22.8 |
| **Sum** | **86.3** | **1,052** | **136** | **95.5** | **1,989** |
| **Relative to the best** | **× 1.03** | **× 5.36** | **× 1.38** | **× 1.11** | **× 5.94** |

### ClickBench queries, 1,000,000 rows, first execution after opening, ms

| Query | openCacheDB, scan | openCacheDB, scan, default cache of 64 MiB | openCacheDB, files through DuckDB SQL | DuckDB | PostgreSQL |
|---|---:|---:|---:|---:|---:|
| Q1 `COUNT(*)` | 0.0097 | 0.0095 | 6.52 | 5.06 | 19.1 |
| Q2 `COUNT(*)`, filter on a rare value | 154 | 140 | 6.58 | 2.88 | 23.2 |
| Q3 `SUM`, `COUNT`, `AVG` | 1.80 | 120 | 6.56 | 2.71 | 29.8 |
| Q5 `COUNT(DISTINCT UserID)` | 11.9 | 123 | 18.8 | 17.0 | 201 |
| Q8 filter, `GROUP BY` few groups | 3.85 | 132 | 6.16 | 3.90 | 26.4 |
| Q9 `COUNT(DISTINCT)` per region, top 10 | 18.8 | 136 | 20.9 | 17.1 | 802 |
| Q16 `GROUP BY UserID`, top 10 | 16.9 | 139 | 18.0 | 15.7 | 402 |
| Q21 `LIKE '%google%'` | 4.63 | 126 | 23.5 | 23.1 | 43.4 |
| Q34 `GROUP BY URL`, top 10 | 44.2 | 165 | 44.4 | 45.8 | 441 |
| Q43 two days of one site, per minute | 1.01 | 44.5 | 12.0 | 5.27 | 24.9 |
| **Sum** | **257** | **1,125** | **164** | **139** | **2,012** |
| **Relative to the best** | **× 1.30** | **× 5.71** | **× 1.39** | **× 1.21** | **× 5.59** |

### ClickBench resources while querying, 1,000,000 rows

| System | CPU s, all 10 queries once | Peak memory MiB, client + server |
|---|---:|---:|
| openCacheDB, scan | 0.24 | 210 |
| openCacheDB, scan, default cache of 64 MiB | 1.23 | 240 |
| openCacheDB, files through DuckDB SQL | 0.50 | 221 |
| DuckDB | 0.32 | 226 |
| PostgreSQL | 2.34 | 31 + 269 |

### ClickBench loading, 1,000,000 rows

| System | Load s | until compacted or indexed, s | CPU s | Peak memory MiB, client + server | of it source rows | Disk MB |
|---|---:|---:|---:|---:|---:|---:|
| openCacheDB | 0.11 | 0.42 | 0.5 | 228 | 165 | 23.1 |
| DuckDB | 0.20 | 0.21 | 0.7 | 293 | 262 | 43.0 |
| PostgreSQL | 0.38 | 1.05 | 2.0 | 165 + 246 | 165 | 158.1 |

### ClickBench queries, 5,000,000 rows, warm, ms

| Query | openCacheDB, scan | openCacheDB, scan, default cache of 64 MiB | openCacheDB, files through DuckDB SQL | DuckDB | PostgreSQL |
|---|---:|---:|---:|---:|---:|
| Q1 `COUNT(*)` | 0.0001 | 0.0001 | 0.92 | 0.44 | 98.2 |
| Q2 `COUNT(*)`, filter on a rare value | 14.0 | 508 | 12.2 | 1.29 | 91.4 |
| Q3 `SUM`, `COUNT`, `AVG` | 2.04 | 502 | 18.3 | 2.61 | 104 |
| Q5 `COUNT(DISTINCT UserID)` | 27.0 | 549 | 40.4 | 29.7 | 899 |
| Q8 filter, `GROUP BY` few groups | 15.9 | 570 | 13.9 | 1.77 | 86.9 |
| Q9 `COUNT(DISTINCT)` per region, top 10 | 50.2 | 577 | 54.2 | 35.2 | 4,378 |
| Q16 `GROUP BY UserID`, top 10 | 40.2 | 593 | 47.2 | 33.5 | 1,392 |
| Q21 `LIKE '%google%'` | 20.9 | 536 | 72.0 | 44.6 | 154 |
| Q34 `GROUP BY URL`, top 10 | 201 | 693 | 144 | 110 | 1,533 |
| Q43 two days of one site, per minute | 1.81 | 149 | 38.4 | 5.23 | 97.6 |
| **Sum** | **373** | **4,678** | **441** | **264** | **8,834** |
| **Relative to the best** | **× 1.29** | **× 14.33** | **× 1.80** | **× 1.10** | **× 14.32** |

### ClickBench queries, 5,000,000 rows, first execution after opening, ms

| Query | openCacheDB, scan | openCacheDB, scan, default cache of 64 MiB | openCacheDB, files through DuckDB SQL | DuckDB | PostgreSQL |
|---|---:|---:|---:|---:|---:|
| Q1 `COUNT(*)` | 0.0091 | 0.0074 | 8.86 | 5.44 | 157 |
| Q2 `COUNT(*)`, filter on a rare value | 717 | 581 | 14.2 | 4.21 | 92.9 |
| Q3 `SUM`, `COUNT`, `AVG` | 6.62 | 596 | 17.9 | 5.32 | 104 |
| Q5 `COUNT(DISTINCT UserID)` | 28.6 | 516 | 46.8 | 40.0 | 913 |
| Q8 filter, `GROUP BY` few groups | 16.8 | 579 | 15.7 | 3.27 | 90.3 |
| Q9 `COUNT(DISTINCT)` per region, top 10 | 55.3 | 605 | 60.0 | 39.8 | 4,603 |
| Q16 `GROUP BY UserID`, top 10 | 49.3 | 589 | 48.1 | 36.3 | 1,394 |
| Q21 `LIKE '%google%'` | 21.5 | 526 | 72.7 | 58.9 | 158 |
| Q34 `GROUP BY URL`, top 10 | 208 | 685 | 168 | 131 | 1,369 |
| Q43 two days of one site, per minute | 2.13 | 148 | 40.9 | 8.34 | 104 |
| **Sum** | **1,105** | **4,824** | **494** | **332** | **8,985** |
| **Relative to the best** | **× 1.76** | **× 13.30** | **× 1.82** | **× 1.21** | **× 13.64** |

### ClickBench resources while querying, 5,000,000 rows

| System | CPU s, all 10 queries once | Peak memory MiB, client + server |
|---|---:|---:|
| openCacheDB, scan | 1.11 | 770 |
| openCacheDB, scan, default cache of 64 MiB | 5.48 | 919 |
| openCacheDB, files through DuckDB SQL | 1.68 | 386 |
| DuckDB | 1.00 | 487 |
| PostgreSQL | 11.95 | 31 + 1,200 |

### ClickBench loading, 5,000,000 rows

| System | Load s | until compacted or indexed, s | CPU s | Peak memory MiB, client + server | of it source rows | Disk MB |
|---|---:|---:|---:|---:|---:|---:|
| openCacheDB | 1.37 | 1.60 | 2.3 | 993 | 665 | 87.2 |
| DuckDB | 0.83 | 0.83 | 2.9 | 820 | 708 | 178.5 |
| PostgreSQL | 1.45 | 3.94 | 8.3 | 666 + 852 | 666 | 754.6 |

### YCSB-C, 100 % reads, 8 clients

| System | Ops/s | min to max | Read ms p50 / p95 / p99 | CPU µs per op | Peak memory MiB, client + server |
|---|---:|---:|---:|---:|---:|
| openCacheDB | 6,669,420 | 6,197,770 to 6,835,698 | 0.0004 / 0.0007 / 0.0009 | 0.6 | 90 |
| openCacheDB, 0.3 | 5,489,852 | 5,224,711 to 6,130,632 | 0.0005 / 0.0009 / 0.0010 | 0.7 | 133 |
| RocksDB | 1,654,018 | 1,622,861 to 1,826,337 | 0.0019 / 0.0028 / 0.0036 | 2.4 | 72 |
| DuckDB | 2,984 | 2,571 to 3,003 | 1.4336 / 6.6519 / 9.6338 | 1,329.8 | 160 |
| Valkey | 52,938 | 48,448 to 54,974 | 0.1362 / 0.2120 / 0.2509 | 27.4 | 32 + 80 |
| Valkey, 3 I/O threads | 88,812 | 86,072 to 92,936 | 0.0794 / 0.1464 / 0.1997 | 40.8 | 32 + 82 |
| Redis | 53,819 | 52,198 to 55,455 | 0.1341 / 0.2140 / 0.2642 | 26.3 | 33 + 83 |
| Redis, 3 I/O threads | 66,824 | 62,905 to 70,455 | 0.1060 / 0.2202 / 0.3174 | 36.6 | 32 + 85 |
| PostgreSQL | 250,316 | 227,476 to 262,466 | 0.0288 / 0.0499 / 0.0783 | 15.6 | 33 + 297 |

### YCSB-A, 50 % reads, 50 % updates, 8 clients

| System | Ops/s | min to max | Read ms p50 / p95 / p99 | Update ms p50 / p95 / p99 | CPU µs per op | Peak memory MiB, client + server | Disk MB after |
|---|---:|---:|---:|---:|---:|---:|---:|
| openCacheDB | 72,923 | 63,264 to 76,671 | 0.0011 / 0.0018 / 0.0023 | 0.2017 / 0.3625 / 0.4649 | 22.1 | 160 | 19 |
| openCacheDB, 0.3 | 46,933 | 46,479 to 47,302 | 0.0010 / 0.0015 / 0.0021 | 0.3379 / 0.4977 / 0.6513 | 27.8 | 179 | 17 |
| RocksDB | 70,570 | 52,073 to 71,011 | 0.0043 / 0.0204 / 0.0283 | 0.2099 / 0.2847 / 0.4239 | 22.4 | 87 | 32 |
| RocksDB, no fsync | 418,692 | 404,871 to 446,037 | 0.0032 / 0.0057 / 0.0085 | 0.0298 / 0.0681 / 0.1060 | 9.1 | 166 | 103 |
| DuckDB | 1,279 | 1,244 to 1,300 | 1.9415 / 8.4541 / 12.3860 | 7.8971 / 19.2680 / 26.0830 | 2,683.7 | 178 | 140 |
| Valkey | 31,098 | 27,585 to 31,217 | 0.2243 / 0.4035 / 0.4895 | 0.2263 / 0.4076 / 0.4977 | 32.9 | 32 + 80 | 51 |
| Valkey, 3 I/O threads | 22,558 | 20,608 to 22,774 | 0.3011 / 0.5222 / 1.7121 | 0.3297 / 0.5530 / 1.5483 | 102.9 | 32 + 81 | 49 |
| Valkey, everysec | 48,345 | 46,029 to 50,816 | 0.1464 / 0.2365 / 0.3011 | 0.1485 / 0.2406 / 0.3051 | 29.6 | 32 + 80 | 61 |
| Valkey, 3 I/O threads, everysec | 92,810 | 80,062 to 94,016 | 0.0753 / 0.1464 / 0.2120 | 0.0763 / 0.1464 / 0.2120 | 38.1 | 32 + 82 | 68 |
| Redis | 28,233 | 26,551 to 28,294 | 0.2488 / 0.4444 / 0.5693 | 0.2529 / 0.4526 / 0.5857 | 38.7 | 32 + 83 | 51 |
| Redis, 3 I/O threads | 42,644 | 38,155 to 45,432 | 0.1690 / 0.3093 / 0.4076 | 0.1690 / 0.3093 / 0.4157 | 48.3 | 32 + 84 | 53 |
| Redis, everysec | 47,930 | 46,603 to 48,442 | 0.1485 / 0.2406 / 0.2929 | 0.1505 / 0.2447 / 0.2970 | 30.1 | 32 + 84 | 60 |
| Redis, 3 I/O threads, everysec | 63,972 | 56,210 to 69,225 | 0.1091 / 0.2386 / 0.3420 | 0.1101 / 0.2386 / 0.3461 | 39.7 | 32 + 85 | 66 |
| PostgreSQL, synchronous_commit off | 75,694 | 73,285 to 79,901 | 0.0742 / 0.2488 / 0.4157 | 0.0855 / 0.2642 / 0.4485 | 48.2 | 33 + 299 | 189 |
| PostgreSQL | 33,741 | 33,576 to 35,874 | 0.1019 / 0.2765 / 0.4485 | 0.3011 / 0.5857 / 1.3189 | 81.0 | 33 + 299 | 189 |

### YCSB-C, 100 % reads, 1 client

| System | Ops/s | min to max | Read ms p50 / p95 / p99 | CPU µs per op | Peak memory MiB, client + server |
|---|---:|---:|---:|---:|---:|
| openCacheDB | 1,820,604 | 1,421,130 to 2,026,423 | 0.0004 / 0.0007 / 0.0009 | 0.5 | 90 |
| openCacheDB, 0.3 | 1,572,284 | 1,519,581 to 2,074,028 | 0.0005 / 0.0009 / 0.0010 | 0.6 | 134 |
| RocksDB | 441,888 | 437,966 to 486,789 | 0.0021 / 0.0030 / 0.0037 | 2.3 | 72 |
| DuckDB | 787 | 764 to 817 | 1.2534 / 1.4991 / 1.6794 | 1,270.0 | 160 |
| Valkey | 25,474 | 24,405 to 26,992 | 0.0376 / 0.0509 / 0.0691 | 37.9 | 32 + 80 |
| Valkey, 3 I/O threads | 21,895 | 19,905 to 24,529 | 0.0433 / 0.0561 / 0.0742 | 91.7 | 31 + 82 |
| Redis | 28,052 | 26,247 to 29,266 | 0.0356 / 0.0463 / 0.0632 | 34.2 | 31 + 87 |
| Redis, 3 I/O threads | 13,280 | 13,251 to 13,600 | 0.0722 / 0.0927 / 0.1193 | 68.8 | 32 + 85 |
| PostgreSQL | 18,139 | 17,237 to 19,128 | 0.0525 / 0.0681 / 0.0865 | 54.1 | 31 + 298 |

### YCSB-A, 50 % reads, 50 % updates, 1 client

| System | Ops/s | min to max | Read ms p50 / p95 / p99 | Update ms p50 / p95 / p99 | CPU µs per op | Peak memory MiB, client + server | Disk MB after |
|---|---:|---:|---:|---:|---:|---:|---:|
| openCacheDB | 36,721 | 34,960 to 37,743 | 0.0009 / 0.0016 / 0.0022 | 0.0489 / 0.0691 / 0.0998 | 11.5 | 114 | 17 |
| openCacheDB, 0.3 | 18,551 | 16,368 to 19,315 | 0.0010 / 0.0015 / 0.0019 | 0.0988 / 0.1608 / 0.2806 | 20.7 | 132 | 16 |
| RocksDB | 19,391 | 19,374 to 20,191 | 0.0038 / 0.0063 / 0.0112 | 0.0927 / 0.1254 / 0.1997 | 20.7 | 76 | 27 |
| DuckDB | 483 | 441 to 485 | 1.2698 / 1.4500 / 1.5647 | 2.8344 / 3.2932 / 3.5553 | 2,011.6 | 159 | 140 |
| Valkey | 11,832 | 11,451 to 12,534 | 0.0361 / 0.0494 / 0.0671 | 0.1234 / 0.1690 / 0.2642 | 53.2 | 31 + 80 | 45 |
| Valkey, 3 I/O threads | 9,940 | 9,927 to 11,567 | 0.0428 / 0.0591 / 0.0824 | 0.1403 / 0.1976 / 0.3051 | 164.2 | 31 + 81 | 45 |
| Redis | 11,473 | 11,321 to 11,638 | 0.0371 / 0.0479 / 0.0648 | 0.1275 / 0.1731 / 0.2642 | 53.4 | 31 + 83 | 45 |
| Redis, 3 I/O threads | 8,819 | 7,860 to 9,077 | 0.0691 / 0.0876 / 0.1091 | 0.1485 / 0.1976 / 0.2888 | 81.4 | 31 + 84 | 44 |
| PostgreSQL | 10,743 | 9,818 to 11,048 | 0.0556 / 0.0773 / 0.1029 | 0.1142 / 0.1812 / 0.2765 | 72.8 | 32 + 298 | 189 |

### YCSB loading, 4 writers, packages of 1,000 rows

| System | Rows/s, confirmed | Peak memory MiB, client + server | of it source rows | Disk MB |
|---|---:|---:|---:|---:|
| openCacheDB | 1,962,863 | 348 | 231 | 16.6 |
| openCacheDB, 0.3 | 1,289,424 | 374 | 230 | 12.6 |
| RocksDB | 2,352,554 | 308 | 230 | 22.8 |
| DuckDB | 433,877 | 446 | 231 | 85.7 |
| Valkey | 1,045,511 | 232 + 81 | 230 | 42.4 |
| Valkey, 3 I/O threads | 880,592 | 232 + 82 | 231 | 42.4 |
| Redis | 1,202,979 | 232 + 83 | 230 | 42.4 |
| Redis, 3 I/O threads | 971,440 | 232 + 80 | 231 | 42.4 |
| PostgreSQL | 827,061 | 232 + 254 | 231 | 188.5 |
