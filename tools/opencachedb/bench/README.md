# openCacheDB benchmark

openCacheDB against Valkey, Redis, DuckDB and PostgreSQL, from 10,000 to 5 million rows. Everything was measured on
2026-12-22 on one machine; nothing is estimated. Limits are computed from measured hardware values and marked as such.

**Newest numbers: [version 0.5](V05.md), on keyed rows and ClickBench.** On this page the newest are those of
[version 0.3](#version-03-writing-filtered-reads-cache). Everything after that section was measured with
version 0.2 and has more sizes.

## Version 0.3: writing, filtered reads, cache

Measured on 2026-12-22 on another machine than the tables further down, with the same number of cores but a slower disk
and slower memory. **Compare numbers only within this section.** "Before" is `main` at `a0f8623`, "after" is version 0.3 on
top of it. Both contain the security checks from the audit, which make short queries slower than in older tables.

### Before and after

5 million rows, medians of 3 runs. The two versions ran one after the other on a shared machine.

| | Before | After | After, `cache_rows` |
|---|---:|---:|---:|
| Write, 4 writers, million rows/s confirmed | 3.09 | **4.16** | |
| Write in columns, 4 writers, million rows/s confirmed | 3.37 | **4.89** | |
| Commit limit measured in the same run, million rows/s | 9.7 | 11.8 | |
| Share of that limit, rows / columns | 32% / 35% | 35% / 41% | |
| Write until merged, million rows/s | 1.28 | **1.63** | |
| Analytics, 8 readers, queries/s | 131 | 149 | **164** |
| Share of memory bandwidth | 0.67% | 0.87% | **0.96%** |
| Point reads, 8 readers, queries/s | 672 | 636 | **733** |
| Reads while rows arrive, queries/s | 161 | 155 | **192** |
| Peak memory while reading, MiB | 288 | 295 | 622 |
| Disk, MB | 22.6 | 22.6 | |

- **Without `cache_rows` nothing changed for reads.** Differences in those lines, up or down, are noise.
- The measured commit limit moved between the two runs, and that hides most of the gain in its share. The next table
  compares fairly.
- **Fixed on the way:** a reader that looked at the log just between two segments started over, and a new batch took 40 to
  57 ms to become visible instead of 4 to 7. It was already possible before. The result file still contains two such cases.

### Writing: where the gain comes from

2 million rows, 7 runs each, the three variants taking turns. The commit limit was 10.7 million rows/s before this test
and 9.5 after it; shares use 10.1.

| Writers | Before | After | After, 200 µs commit window |
|---:|---:|---:|---:|
| 1 | 1.76 (17%) | 1.90 (19%) | 2.05 (20%) |
| 4 | 3.20 (32%) | **4.34 (43%)** | 3.46 (34%) |
| 8 | 3.39 (34%) | **4.36 (43%)** | 3.85 (38%) |
| 16 | 3.63 (36%) | **5.11 (51%)** | 4.48 (44%) |
| p99 of a commit, 16 writers, ms | 31 | 22 | 21 |

Million rows/s confirmed, share of the commit limit in brackets.

- **Missed goal: 70 to 85 percent of the limit.** 43 percent is reached with 4 writers and 51 with 16.
- **The commit window does not help.** The idea was to let one sync wait a moment for more writers. But whatever arrives
  during a sync already shares the next one, and a bigger group writes more bytes, which this disk charges for. From 4
  writers on, waiting costs 12 to 20 percent. A single writer never waits, so the window cannot explain its difference. The
  window is there (`commit_window`) and off by default.
- **What helped:** the commit thread copies less while others wait for it, two threads write Parquet instead of one, and
  log segments are reused under load instead of being allocated again.
- **Tried and dropped:** LZ4 in the log cost a quarter of the throughput with one writer. A third Parquet thread gained
  nothing.

### Filtered reads inside the Rust process

`Ingestor::scan`, one tenant with 500,000 rows in 31 blocks, one thread, 200 runs, p50 in milliseconds. Each query also adds
up a column. The last column is the 16 bytes per result row against 40.2 GB/s of all four cores.

| Query | Rows | Every block | Zone maps | Zone maps and cache | Blocks skipped | Share of memory bandwidth, cached |
|---|---:|---:|---:|---:|---:|---:|
| one day | 16,387 | 36.9 | 2.8 | 0.024 | 29 of 31 | 27% |
| one hour | 387 | 36.7 | 1.5 | 0.004 | 30 of 31 | 3.6% |
| one day, costliest 1% | 157 | 38.4 | 2.9 | 0.027 | 29 of 31 | 0.2% |
| costliest 0.1%, all days | 466 | 38.6 | 38.1 | 0.71 | **0 of 31** | under 0.1% |
| all rows | 500,000 | 37.6 | 37.5 | 0.66 | 0 of 31 | 30% |

- **Zone maps help with time, not with cost.** Files are sorted by time. The costs here are random, so every block holds an
  expensive row and none can be skipped.
- **Blocks stay at 16,384 rows, not 65,536.** With the larger ones DuckDB needed 4.6 instead of 4.0 ms for one day and 4.1
  instead of 2.8 ms for a point read.
- **The minimum and maximum were in the Parquet footer already,** and DuckDB uses them. That is why the Python reader gains
  nothing without the cache.
- **No mmap.** The columns are compressed, so they have to be unpacked anyway, and mapping files needs `unsafe`. Unpacked
  blocks are kept instead, and a time range is a slice of them without a copy.
- The machine is shared: later runs of the same program needed up to 1.6 times as long for the uncached queries. The order
  of the columns stayed the same.
- These times are function calls in one process. Do not compare them with the queries per second of the other systems.

### Against the other systems

5 million rows, 10 tenants, medians of 3 runs, all five systems on this machine on the same day. The openCacheDB columns are
"after" from above. The others were measured an hour earlier. Shares use the limits of the respective run.

| | openCacheDB | openCacheDB, cached | Valkey | Redis | DuckDB | PostgreSQL |
|---|---:|---:|---:|---:|---:|---:|
| Write, 4 writers, million rows/s confirmed | **4.16** | | 0.17 | 0.18 | 0.55 | 0.51 |
| Share of the commit limit | **35%** | | 1.8% | 1.9% | 5.8% | 5.4% |
| Analytics, 1 reader, queries/s | 40.5 | 41.0 | 0.75 | 0.93 | **104** | 11.6 |
| Analytics, 8 readers, queries/s | 149 | **164** | 0.72 | 0.89 | 159 | 31.1 |
| Share of memory bandwidth, 8 readers | 0.87% | **0.96%** | 0.00% | 0.01% | 0.89% | 0.17% |
| Point reads through SQL, 8 readers, queries/s | 636 | 733 | **6,115** | 5,245 | 1,839 | 3,391 |
| Peak memory while reading, MiB | 295 | 622 | 1,212 | 1,062 | **294** | 1,143 |
| Disk, MB | **22.6** | 22.6 | 513 | 513 | 95 | 810 |

- With 8 readers, openCacheDB and DuckDB are level in analytics. DuckDB with rows sorted by tenant and time reaches 254
  queries/s (1.42% of the memory bandwidth) and is faster than both openCacheDB variants.
- For point reads there is a separate index without SQL, see [`POINT.md`](POINT.md). ClickBench queries and YCSB:
  [`CLICKBENCH_YCSB.md`](CLICKBENCH_YCSB.md).
- `cache_rows` pays with memory, and `top_cost` even gets slower with it (64 instead of 43 ms at the median). It is off by
  default.

All tables, also for 500,000 rows:

```bash
python run.py --report results/2026-12-22-v03.json.gz          # after
python run.py --report results/2026-12-22-v03-before.json.gz   # before
python run.py --report results/2026-12-22-v03-systems.json.gz  # all five systems, openCacheDB still without the audit
```

The runs used `--rows 5000000 500000 --cap 3 --mixed-seconds 6 --per-query 300`.
`results/2026-12-22-v03-scan.json` is the output of the example `ocdb-scan`.

## Result, version 0.2

5 million rows, 10 tenants, medians of 3 runs. All sizes are in the [tables](#tables).

| | openCacheDB | Valkey | Redis | DuckDB | PostgreSQL |
|---|---:|---:|---:|---:|---:|
| Write, 4 writers, million rows/s confirmed | **5.23** | 0.26 | 0.28 | 0.78 | 0.65 |
| The same until merged, rewritten or vacuumed | **1.95** | 0.22 | 0.23 | 0.72 | 0.60 |
| Analytics, 8 readers, queries/s | 211 | 1.1 | 1.4 | **238** | 49 |
| Point reads, 8 readers, queries/s | 1,544 | 7,779 | **7,911** | 2,220 | 4,241 |
| Mixed reads while rows arrive, queries/s | 238 | 1.5 | 1.7 | **254** | 55 |
| Rows/s taken in meanwhile (20,000 offered) | 20,111 | 73 | 85 | 20,095 | 20,088 |
| Updates of single rows, 8 clients, per second | none | **6,255** | 5,891 | 1,774 | 4,485 |
| CPU seconds per million rows written | **0.85** | 6.2 | 5.8 | 3.2 | 4.8 |
| Peak memory while reading, MiB | **299** | 1,244 | 1,085 | 306 | 1,137 |
| Disk, MB (CSV: 268) | **23** | 513 | 513 | 95 | 810 |

- **Writing: openCacheDB is fastest from 100,000 rows on**, 3 to 7 times as fast as the next system, DuckDB. At
  10,000 rows (ten batches) it is only fourth, and the runs differ by a factor of 4.
- **Analytics: level with DuckDB, not faster.** From 100,000 rows on the two are within 13 percent of each other. DuckDB
  with rows sorted by tenant and time is 25 to 46 percent faster than openCacheDB.
- **Point reads: openCacheDB is slowest at every size.** Redis and Valkey answer 4 to 6 times as many.
- **Disk: 4 times smaller than DuckDB, 23 times smaller than Redis, 36 times smaller than PostgreSQL.**

**Missed goal: new rows visible within 1 ms.** Inside the Rust process a batch is visible before it is confirmed. The
Python reader needs 3.1 to 3.3 ms at the median, with p99 up to 31 ms. In a separate check, DuckDB alone took more than
1 ms to insert a batch of 1,000 rows into a table in memory. If nothing is new, the check costs 6 µs.

## Version 0.1 to 0.2

Same machine, 500,000 rows. "Before" is commit `1ab2667`, where each batch was a file and nothing merged them.

| | Before | After | |
|---|---:|---:|---:|
| Write, 1 writer, rows/s | 1.34 million | 4.04 million | 3.0× |
| Write, 4 writers, rows/s | 3.14 million | 5.53 million | 1.8× |
| Analytics, 1 reader, queries/s | 112 | 318 | 2.8× |
| Analytics, 8 readers, queries/s | 237 | 969 | 4.1× |
| Disk, MB | 9.6 | 2.3 | 4.2× smaller |
| Reads while rows arrive, queries/s | 53 | 973 | about 18× |

The last line compares slightly different mixes: the new one also contains point reads, which are fast. Before, seeing
new rows meant opening a scope for each query. The two runs used different versions of the benchmark.

## When to take what

| Take | When | Seen here |
|---|---|---|
| openCacheDB | many rows are appended, kept long and analysed per tenant, and tenants must be sealed off | from 100,000 rows on |
| DuckDB | one process owns the data, or queries join tables | join of 5 million rows: 21 ms, PostgreSQL 166 ms. openCacheDB cannot join across tenants at all |
| PostgreSQL | rows change, or the data is small | updates at every size; analytics up to 100,000 rows, that is 10,000 per tenant. Between 100,000 and 500,000 rows openCacheDB overtakes it |
| Redis, Valkey | single keys are read or replaced | at every size, 0.06 ms per read |

openCacheDB has no updates. It can only append rows and erase a whole tenant.

## Limits

**Writing.** The machine can overwrite and sync 64 KiB 15,360 times per second. With one sync per batch of 1,000 rows that
is 15.4 million rows/s. openCacheDB reaches 34 to 36 percent of it from 500,000 rows on, the others at most 6 percent. One
sync covers several batches, so this is a yardstick and not a hard ceiling. Merging is the narrower part: until
everything is merged, 1.6 to 2.0 million rows/s remain, and that is the rate to plan with for constant load.

**Disk.** 2.9 bytes per row is the entropy of the columns taken one by one. openCacheDB needs 4.5, so the
minimum would be 63 percent of its size; DuckDB needs 19, Redis 103 and PostgreSQL 162. The values are random. Real data compresses differently.

**Reading.** Memory delivers 57.5 GB/s. Looking only at the bytes the queries need, that would allow about 25,500 analytics
queries/s at 5 million rows. No system gets above 1.3 percent. With little data the cost per call dominates: at 10,000
rows openCacheDB reaches 56 percent of the rate of an empty query. All clients are threads of one Python process and
share its interpreter lock, which caps small queries for every system.

**Memory.** openCacheDB held 140 MiB while writing 5 million rows. The log takes at least 16 MiB on disk, because
segments are allocated in advance. That is why 10,000 rows cost 3,489 written bytes each, and 5 million only 103.

## How it was measured

- **Data:** `usage_events` over 30 days, 10 tenants, batches of 1,000 rows of one tenant each, the same for all systems.
- **Queries:** `window` (one day), `top_cost` (30 days, grouped by query), `daily_p95` (30 days, p95 per day), `last_20`
  (newest rows of one query), and a point read by tenant and timestamp. Before any time counts, all five systems must give
  the same answers; otherwise the run stops.
- **Durability:** every confirmed batch is synced to disk in all systems. "everysec" is the usual, weaker setting of
  Redis and Valkey and can lose about a second.
- **Order:** the systems take turns at going first. Each phase runs in a process of its own.
- **PostgreSQL:** `COPY`, an index on `(tenant_id, ts_ms)`, row-level security, 1 GB shared buffers. Its memory includes these
  buffers, which stay filled from the larger sizes measured before.
- **Redis and Valkey:** one string per row and sorted sets by time and by query. They have no query language, so analytics
  are Lua scripts, and those block the server while they run. That is why writes stall during analytics. In practice you
  would keep counters ready or use a search module, and be much faster. **This was not measured.**
- **During ingest:** 20 batches per second for 8 seconds. Everybody stops after 16 seconds, finished or not.

## Read with care

- **Synced is not the same as safe here.** This is a virtual machine whose file system is mounted with `nobarrier`, so a
  sync is faster than on a real disk. This affects all systems, but openCacheDB's write numbers depend on it most.
- **Writers differ.** openCacheDB's writer is a Rust program; the others are written to from Python. Data for Redis, Valkey
  and PostgreSQL is encoded before the clock starts.
- **Crash safety is tested with `kill -9`,** in the crate's tests. A power failure is not tested.
- **Few samples for slow queries.** Redis and Valkey answer only a handful of analytics queries within the time limit at
  2 and 5 million rows. Their p95 and p99 there are little more than the slowest one.
- **One machine, 3 runs.** Small differences are noise; the tables give minimum and maximum for writing.
- **DuckDB does not isolate tenants.** Its queries filter by tenant, but nothing enforces that.

## Run it

Needs Rust, Docker (for Redis and Valkey) and PostgreSQL 16. The full run takes about 95 minutes.

```bash
pip install duckdb pyarrow numpy "psycopg[binary]" redis hiredis msgpack
```

```bash
python run.py --out results.json.gz
```

```bash
python run.py --report results/2026-12-22.json.gz
```

The last command prints the tables below from the stored samples. This run used `--cap 5 --mixed-seconds 8` and the largest
size first. `results/2026-12-22-before.json.gz` has the older format; read it with `run.py` from commit `1ab2667`.

## Tables

Intel(R) Xeon(R) Processor @ 2.30GHz, 4 virtual cores, 16,087 MiB memory, Linux 6.18.44, Python 3.13.18, DuckDB 2.0.1, pyarrow
27.0.0, PostgreSQL 16.16, Redis 8.12.2, Valkey 9.2.2, commit `803c7cb`. Three values in one cell are p50 / p95 / p99.
"DuckDB, sorted" is a copy sorted by tenant and time. Memory in brackets is the server's share.

### Overview

| Rows | System | Write, 4 writers, rows/s | Analytics, 8 readers, q/s | Point reads, 8 readers, q/s | Reads during ingest, q/s | Peak memory reading, MiB (server) | Disk MB |
|---:|---|---:|---:|---:|---:|---:|---:|
| 10,000 | openCacheDB | 502,513 | 1,404 | 1,905 | 1,315 | 195 | 0.1 |
| 10,000 | Valkey | 523,560 | 1,046 | 8,247 | 154 | 128 (18) | 1.0 |
| 10,000 | Redis | 434,783 | 1,096 | 8,000 | 172 | 129 (18) | 1.0 |
| 10,000 | DuckDB | 714,286 | 2,250 | 3,509 | 1,546 | 152 | 0.5 |
| 10,000 | PostgreSQL | 653,595 | 4,938 | 5,202 | 3,308 | 975 (881) | 1.5 |
| 100,000 | openCacheDB | 3,184,713 | 1,391 | 1,860 | 1,247 | 205 | 0.5 |
| 100,000 | Valkey | 416,667 | 92.1 | 8,264 | 74.1 | 147 (36) | 9.6 |
| 100,000 | Redis | 389,105 | 111 | 9,050 | 93.0 | 147 (37) | 9.6 |
| 100,000 | DuckDB | 1,088,139 | 1,495 | 2,778 | 1,268 | 156 | 1.6 |
| 100,000 | PostgreSQL | 662,252 | 2,195 | 5,102 | 1,715 | 978 (883) | 16.1 |
| 500,000 | openCacheDB | 5,524,862 | 970 | 1,762 | 973 | 214 | 2.3 |
| 500,000 | Valkey | 362,319 | 16.8 | 9,132 | 17.5 | 229 (118) | 48.6 |
| 500,000 | Redis | 359,712 | 20.3 | 9,456 | 22.5 | 222 (111) | 48.6 |
| 500,000 | DuckDB | 909,091 | 964 | 2,985 | 1,013 | 177 | 9.7 |
| 500,000 | PostgreSQL | 791,139 | 573 | 4,988 | 633 | 997 (903) | 80.8 |
| 2,000,000 | openCacheDB | 5,291,005 | 472 | 1,515 | 500 | 248 | 9.1 |
| 2,000,000 | Valkey | 307,220 | 3.2 | 8,850 | 3.9 | 575 (465) | 204.5 |
| 2,000,000 | Redis | 291,545 | 4.2 | 9,456 | 5.5 | 510 (399) | 204.5 |
| 2,000,000 | DuckDB | 921,659 | 516 | 2,740 | 530 | 227 | 41.7 |
| 2,000,000 | PostgreSQL | 704,225 | 140 | 5,083 | 157 | 1,014 (919) | 323.7 |
| 5,000,000 | openCacheDB | 5,230,126 | 211 | 1,544 | 238 | 299 | 22.6 |
| 5,000,000 | Valkey | 263,158 | 1.0 | 7,782 | 1.5 | 1,244 (1,133) | 512.9 |
| 5,000,000 | Redis | 274,725 | 1.4 | 7,905 | 1.7 | 1,085 (974) | 512.9 |
| 5,000,000 | DuckDB | 777,605 | 238 | 2,222 | 254 | 306 | 94.9 |
| 5,000,000 | PostgreSQL | 653,595 | 49.3 | 4,242 | 55.4 | 1,137 (1,043) | 809.7 |

### Writing

| Rows | Writers | System | Rows/s confirmed, median (min to max) | Rows/s until settled | Commit ms p50 / p95 / p99 | Memory MiB | CPU s per million rows | Bytes written per row | Disk MB | Smaller than CSV |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 10,000 | 1 | openCacheDB | 564,972 (485,437 to 1,129,944) | 297,619 | 0.29 / 11.0 / 14.3 | 3.1 | 2.0 | 3,490 | 0.1 | 5.7× |
| 10,000 | 1 | Valkey | 490,196 (458,716 to 500,000) | 68,966 | 1.9 / 2.8 / 3.4 | 15.6 | 2.7 | 287 | 1.0 | 0.5× |
| 10,000 | 1 | Redis | 454,545 (420,168 to 478,469) | 225,225 | 2.1 / 2.8 / 3.5 | 16.8 | 2.7 | 288 | 1.0 | 0.5× |
| 10,000 | 1 | DuckDB | 427,350 (347,222 to 478,469) | 341,297 | 2.3 / 3.5 / 4.1 | 8.4 | 3.4 | 150 | 0.5 | 1.0× |
| 10,000 | 1 | PostgreSQL | 322,581 (277,778 to 325,733) | 173,310 | 3.0 / 4.7 / 5.1 | 860 | 8.0 | 340 | 1.4 | 0.4× |
| 10,000 | 4 | openCacheDB | 502,513 (386,100 to 1,628,664) | 276,243 | 0.81 / 13.9 / 14.0 | 3.3 | 2.0 | 3,489 | 0.1 | 5.7× |
| 10,000 | 4 | openCacheDB, columns | 746,269 (602,410 to 2,277,904) | 334,448 | 0.56 / 8.4 / 8.7 | 2.0 | 1.0 | 3,489 | 0.1 | 5.7× |
| 10,000 | 4 | Valkey | 523,560 (446,429 to 588,235) | 78,125 | 6.8 / 9.6 / 9.9 | 17.0 | 3.8 | 285 | 1.0 | 0.5× |
| 10,000 | 4 | Valkey, everysec | 632,911 (581,395 to 649,351) | 261,097 | 6.0 / 6.7 / 7.3 | 16.5 | 3.7 | 278 | 1.0 | 0.5× |
| 10,000 | 4 | Redis | 434,783 (371,747 to 492,611) | 66,667 | 8.1 / 11.1 / 13.0 | 17.3 | 3.9 | 287 | 1.0 | 0.5× |
| 10,000 | 4 | Redis, everysec | 531,915 (295,858 to 591,716) | 71,942 | 7.1 / 14.0 / 14.3 | 17.2 | 3.8 | 280 | 1.0 | 0.5× |
| 10,000 | 4 | DuckDB | 714,286 (584,795 to 714,286) | 490,196 | 4.6 / 9.7 / 9.9 | 9.0 | 3.4 | 150 | 0.5 | 1.0× |
| 10,000 | 4 | PostgreSQL | 653,595 (505,051 to 699,301) | 263,852 | 4.9 / 9.0 / 10.0 | 860 | 9.1 | 362 | 1.5 | 0.4× |
| 100,000 | 1 | openCacheDB | 2,590,674 (2,421,308 to 2,645,503) | 1,497,006 | 0.27 / 0.48 / 3.9 | 11.9 | 0.60 | 420 | 0.5 | 10.6× |
| 100,000 | 1 | Valkey | 440,529 (431,034 to 442,478) | 265,957 | 2.2 / 3.1 / 4.0 | 30.4 | 2.8 | 269 | 9.6 | 0.6× |
| 100,000 | 1 | Redis | 416,667 (387,597 to 434,783) | 263,852 | 2.3 / 3.2 / 3.6 | 31.1 | 2.9 | 266 | 9.6 | 0.6× |
| 100,000 | 1 | DuckDB | 408,163 (395,257 to 487,805) | 349,650 | 2.1 / 2.9 / 6.6 | 15.6 | 2.4 | 107 | 1.3 | 4.1× |
| 100,000 | 1 | PostgreSQL | 308,642 (305,810 to 320,513) | 245,098 | 3.2 / 3.7 / 4.1 | 873 | 4.9 | 356 | 16.0 | 0.3× |
| 100,000 | 4 | openCacheDB | 3,184,713 (3,134,796 to 3,759,398) | 1,647,446 | 0.61 / 3.1 / 10.8 | 12.6 | 0.60 | 418 | 0.5 | 10.6× |
| 100,000 | 4 | openCacheDB, columns | 3,717,472 (2,976,190 to 3,831,418) | 1,661,130 | 0.57 / 4.2 / 10.5 | 10.6 | 0.50 | 418 | 0.5 | 10.6× |
| 100,000 | 4 | Valkey | 416,667 (294,118 to 500,000) | 271,003 | 9.4 / 15.3 / 17.3 | 33.7 | 3.5 | 266 | 9.6 | 0.6× |
| 100,000 | 4 | Valkey, everysec | 485,437 (393,701 to 500,000) | 266,667 | 8.0 / 13.4 / 14.5 | 32.7 | 3.4 | 258 | 9.6 | 0.6× |
| 100,000 | 4 | Redis | 389,105 (387,597 to 409,836) | 258,398 | 9.6 / 12.7 / 14.9 | 32.2 | 3.5 | 267 | 9.6 | 0.6× |
| 100,000 | 4 | Redis, everysec | 485,437 (458,716 to 546,448) | 343,643 | 7.8 / 10.3 / 10.6 | 31.7 | 3.2 | 258 | 9.6 | 0.6× |
| 100,000 | 4 | DuckDB | 1,088,139 (769,231 to 1,096,491) | 787,402 | 3.8 / 7.1 / 9.2 | 20.2 | 2.6 | 109 | 1.6 | 3.4× |
| 100,000 | 4 | PostgreSQL | 662,252 (531,915 to 675,676) | 423,729 | 5.8 / 11.1 / 14.0 | 874 | 5.4 | 356 | 16.1 | 0.3× |
| 500,000 | 1 | openCacheDB | 4,032,258 (3,906,250 to 4,237,288) | 1,597,444 | 0.21 / 0.36 / 0.52 | 33.2 | 0.66 | 187 | 2.3 | 11.7× |
| 500,000 | 1 | Valkey | 342,466 (328,947 to 373,134) | 255,102 | 2.8 / 4.2 / 5.5 | 118 | 4.0 | 353 | 48.6 | 0.6× |
| 500,000 | 1 | Redis | 364,964 (362,319 to 381,679) | 276,243 | 2.6 / 3.9 / 4.9 | 109 | 3.7 | 352 | 48.6 | 0.6× |
| 500,000 | 1 | DuckDB | 427,350 (403,226 to 450,450) | 416,667 | 2.2 / 2.6 / 3.2 | 38.2 | 2.5 | 103 | 5.0 | 5.4× |
| 500,000 | 1 | PostgreSQL | 312,500 (308,642 to 316,456) | 284,091 | 3.1 / 3.8 / 4.7 | 872 | 4.1 | 358 | 80.7 | 0.3× |
| 500,000 | 4 | openCacheDB | 5,524,862 (4,587,156 to 5,747,126) | 1,597,444 | 0.55 / 1.2 / 7.8 | 35.3 | 0.70 | 218 | 2.3 | 11.7× |
| 500,000 | 4 | openCacheDB, columns | 5,733,945 (5,263,158 to 6,009,615) | 1,677,852 | 0.46 / 1.1 / 7.7 | 31.5 | 0.60 | 218 | 2.3 | 11.7× |
| 500,000 | 4 | Valkey | 362,319 (342,466 to 393,701) | 280,899 | 10.6 / 16.0 / 20.0 | 131 | 4.2 | 350 | 48.6 | 0.6× |
| 500,000 | 4 | Valkey, everysec | 390,625 (375,940 to 413,223) | 284,091 | 9.3 / 15.9 / 21.1 | 137 | 4.4 | 347 | 48.6 | 0.6× |
| 500,000 | 4 | Redis | 359,712 (344,828 to 400,000) | 267,380 | 10.6 / 14.5 / 17.6 | 112 | 4.1 | 355 | 48.6 | 0.6× |
| 500,000 | 4 | Redis, everysec | 423,729 (403,226 to 431,034) | 294,118 | 9.3 / 12.7 / 16.6 | 111 | 3.9 | 345 | 48.6 | 0.6× |
| 500,000 | 4 | DuckDB | 909,091 (902,527 to 970,874) | 789,889 | 3.5 / 6.2 / 42.4 | 49.0 | 2.7 | 115 | 9.7 | 2.8× |
| 500,000 | 4 | PostgreSQL | 791,139 (591,716 to 811,688) | 628,141 | 4.5 / 10.2 / 23.1 | 874 | 4.1 | 356 | 80.8 | 0.3× |
| 2,000,000 | 4 | openCacheDB | 5,291,005 (4,830,918 to 6,493,506) | 1,886,792 | 0.55 / 1.3 / 3.6 | 83.6 | 0.84 | 127 | 9.1 | 11.8× |
| 2,000,000 | 4 | openCacheDB, columns | 5,479,452 (5,361,930 to 6,410,256) | 1,869,159 | 0.52 / 1.3 / 2.7 | 85.4 | 0.75 | 127 | 9.1 | 11.8× |
| 2,000,000 | 4 | Valkey | 307,220 (294,985 to 327,332) | 246,305 | 11.7 / 20.8 / 30.5 | 470 | 5.4 | 432 | 204.5 | 0.5× |
| 2,000,000 | 4 | Valkey, everysec | 335,008 (311,042 to 349,650) | 256,739 | 10.5 / 21.6 / 29.7 | 459 | 5.1 | 422 | 204.5 | 0.5× |
| 2,000,000 | 4 | Redis | 291,545 (284,900 to 326,797) | 226,244 | 12.7 / 19.5 / 28.6 | 400 | 5.6 | 426 | 204.5 | 0.5× |
| 2,000,000 | 4 | Redis, everysec | 342,466 (311,526 to 352,734) | 230,415 | 11.4 / 16.6 / 26.2 | 407 | 5.4 | 430 | 204.5 | 0.5× |
| 2,000,000 | 4 | DuckDB | 921,659 (884,956 to 980,392) | 816,327 | 3.4 / 6.3 / 40.7 | 73.9 | 2.8 | 114 | 41.7 | 2.6× |
| 2,000,000 | 4 | PostgreSQL | 704,225 (694,444 to 724,638) | 623,053 | 5.0 / 10.1 / 13.8 | 874 | 4.4 | 355 | 323.7 | 0.3× |
| 5,000,000 | 4 | openCacheDB | 5,230,126 (4,950,495 to 5,296,610) | 1,953,125 | 0.52 / 1.2 / 9.6 | 140 | 0.85 | 103 | 22.6 | 11.9× |
| 5,000,000 | 4 | openCacheDB, columns | 5,580,357 (3,731,343 to 5,875,441) | 2,049,180 | 0.48 / 1.2 / 13.8 | 147 | 0.72 | 102 | 22.6 | 11.9× |
| 5,000,000 | 4 | Valkey | 263,158 (242,718 to 271,739) | 222,222 | 13.1 / 27.7 / 38.7 | 971 | 6.2 | 413 | 512.9 | 0.5× |
| 5,000,000 | 4 | Valkey, everysec | 310,559 (308,642 to 337,838) | 255,102 | 10.8 / 23.1 / 30.7 | 1,057 | 5.6 | 418 | 512.9 | 0.5× |
| 5,000,000 | 4 | Redis | 274,725 (265,957 to 297,619) | 231,481 | 13.1 / 20.7 / 40.8 | 855 | 5.8 | 412 | 512.9 | 0.5× |
| 5,000,000 | 4 | Redis, everysec | 364,964 (362,319 to 375,940) | 284,091 | 10.1 / 14.0 / 38.6 | 1,128 | 5.1 | 427 | 512.9 | 0.5× |
| 5,000,000 | 4 | DuckDB | 777,605 (679,348 to 792,393) | 718,391 | 4.2 / 8.1 / 45.8 | 105 | 3.3 | 113 | 94.9 | 2.8× |
| 5,000,000 | 4 | PostgreSQL | 653,595 (622,665 to 694,444) | 598,802 | 5.3 / 11.5 / 16.4 | 1,291 | 4.8 | 355 | 809.7 | 0.3× |

### Analytics, 1 reader

| Rows | System | window ms | top_cost ms | daily_p95 ms | last_20 ms | Queries/s | CPU ms per query | Peak memory MiB (server) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 10,000 | openCacheDB | 1.2 / 1.6 / 1.9 | 2.0 / 2.4 / 3.0 | 2.0 / 2.6 / 2.9 | 1.5 / 1.8 / 2.2 | 571 | 1.8 | 128 |
| 10,000 | Valkey | 0.10 / 0.58 / 1.1 | 1.8 / 3.5 / 4.0 | 1.6 / 3.2 / 3.8 | 0.12 / 0.34 / 0.57 | 1,111 | 0.89 | 128 (18) |
| 10,000 | Redis | 0.09 / 0.48 / 0.66 | 1.7 / 2.0 / 2.3 | 1.5 / 1.8 / 2.2 | 0.11 / 0.23 / 0.30 | 1,135 | 0.88 | 128 (18) |
| 10,000 | DuckDB | 1.0 / 1.3 / 1.4 | 1.5 / 1.8 / 2.1 | 1.6 / 1.9 / 2.2 | 1.6 / 2.0 / 2.2 | 681 | 1.8 | 133 |
| 10,000 | DuckDB, sorted | 1.1 / 1.2 / 1.4 | 1.6 / 1.8 / 2.0 | 1.7 / 1.9 / 2.1 | 1.6 / 2.0 / 2.3 | 645 | 1.9 | 133 |
| 10,000 | PostgreSQL | 0.09 / 0.15 / 0.25 | 0.39 / 0.49 / 0.64 | 0.32 / 0.42 / 0.59 | 0.17 / 0.25 / 0.33 | 3,922 | 0.28 | 963 (869) |
| 100,000 | openCacheDB | 1.6 / 1.9 / 2.1 | 2.4 / 2.8 / 3.3 | 2.9 / 3.2 / 3.7 | 1.9 / 2.1 / 2.3 | 482 | 2.2 | 129 |
| 100,000 | Valkey | 0.18 / 2.5 / 3.5 | 18.7 / 21.5 / 30.5 | 21.0 / 24.2 / 33.1 | 0.27 / 0.43 / 0.68 | 95.6 | 10.8 | 146 (36) |
| 100,000 | Redis | 0.17 / 2.1 / 2.7 | 16.6 / 18.6 / 21.6 | 18.8 / 20.4 / 23.4 | 0.26 / 0.42 / 0.57 | 112 | 9.2 | 146 (36) |
| 100,000 | DuckDB | 1.4 / 2.1 / 2.5 | 2.2 / 3.2 / 3.8 | 2.7 / 3.7 / 4.1 | 2.5 / 3.5 / 3.9 | 421 | 2.9 | 134 |
| 100,000 | DuckDB, sorted | 1.4 / 2.0 / 2.3 | 2.0 / 3.0 / 3.4 | 2.4 / 3.5 / 4.1 | 2.3 / 3.3 / 3.7 | 508 | 2.4 | 136 |
| 100,000 | PostgreSQL | 0.16 / 0.32 / 0.40 | 2.0 / 2.5 / 3.2 | 2.8 / 3.3 / 4.0 | 1.0 / 1.3 / 1.6 | 653 | 1.7 | 964 (870) |
| 500,000 | openCacheDB | 1.7 / 2.1 / 2.2 | 3.0 / 3.6 / 4.0 | 5.3 / 6.0 / 6.5 | 2.5 / 2.9 / 3.1 | 318 | 3.4 | 130 |
| 500,000 | Valkey | 2.8 / 7.9 / 9.4 | 94.4 / 123 / 145 | 104 / 129 / 145 | 0.34 / 0.51 / 0.57 | 19.0 | 62.3 | 228 (118) |
| 500,000 | Redis | 2.9 / 6.8 / 9.4 | 91.7 / 107 / 114 | 99.3 / 115 / 119 | 0.34 / 0.68 / 0.82 | 20.1 | 56.9 | 218 (108) |
| 500,000 | DuckDB | 1.2 / 1.5 / 1.7 | 2.0 / 2.6 / 3.4 | 3.0 / 3.6 / 4.5 | 2.2 / 2.8 / 3.3 | 453 | 4.4 | 148 |
| 500,000 | DuckDB, sorted | 1.2 / 1.5 / 1.7 | 2.2 / 2.6 / 3.1 | 3.7 / 4.3 / 4.8 | 2.2 / 2.7 / 3.2 | 420 | 3.3 | 140 |
| 500,000 | PostgreSQL | 0.37 / 0.51 / 0.68 | 8.8 / 9.3 / 10.1 | 13.8 / 14.4 / 15.4 | 2.1 / 4.0 / 4.9 | 158 | 7.2 | 968 (873) |
| 2,000,000 | openCacheDB | 2.2 / 3.1 / 3.3 | 6.6 / 9.8 / 10.5 | 17.0 / 23.2 / 24.6 | 6.1 / 9.1 / 9.7 | 118 | 9.5 | 135 |
| 2,000,000 | Valkey | 13.5 / 48.0 / 48.0 | 464 / 596 / 596 | 500 / 650 / 650 | 0.34 / 1.1 / 1.1 | 3.9 | 440 | 566 (456) |
| 2,000,000 | Redis | 10.8 / 36.0 / 36.8 | 383 / 414 / 414 | 424 / 473 / 487 | 0.33 / 0.56 / 0.64 | 4.8 | 319 | 506 (396) |
| 2,000,000 | DuckDB | 1.4 / 1.7 / 2.4 | 3.4 / 4.4 / 5.0 | 6.7 / 8.0 / 9.0 | 2.6 / 3.4 / 3.9 | 283 | 9.1 | 166 |
| 2,000,000 | DuckDB, sorted | 1.2 / 1.5 / 1.7 | 2.7 / 3.4 / 4.1 | 7.3 / 8.5 / 9.3 | 2.3 / 2.8 / 3.2 | 290 | 6.3 | 152 |
| 2,000,000 | PostgreSQL | 1.1 / 1.3 / 1.6 | 35.7 / 37.4 / 40.5 | 64.8 / 68.1 / 74.2 | 2.3 / 3.9 / 4.5 | 38.8 | 32.1 | 971 (876) |
| 5,000,000 | openCacheDB | 2.7 / 3.5 / 4.1 | 12.8 / 16.7 / 19.9 | 39.4 / 46.0 / 50.2 | 12.4 / 16.0 / 20.1 | 58.8 | 19.9 | 143 |
| 5,000,000 | Valkey | 32.6 / 66.7 / 66.7 | 1,540 / 2,920 / 2,920 | 1,710 / 2,730 / 2,730 | 0.43 / 0.66 / 0.66 | 1.2 | 1,938 | 1,229 (1,119) |
| 5,000,000 | Redis | 34.1 / 103 / 103 | 1,260 / 1,620 / 1,620 | 1,500 / 1,660 / 1,660 | 0.41 / 0.58 / 0.58 | 1.4 | 1,462 | 1,078 (967) |
| 5,000,000 | DuckDB | 1.8 / 2.4 / 3.0 | 7.1 / 9.3 / 10.3 | 15.5 / 19.3 / 21.1 | 3.1 / 4.3 / 5.7 | 141 | 22.0 | 203 |
| 5,000,000 | DuckDB, sorted | 1.6 / 2.3 / 2.8 | 4.2 / 5.8 / 6.7 | 13.2 / 17.0 / 19.2 | 3.0 / 4.2 / 5.0 | 189 | 13.9 | 155 |
| 5,000,000 | PostgreSQL | 2.4 / 4.2 / 4.5 | 60.0 / 90.6 / 99.7 | 164 / 264 / 267 | 2.6 / 4.8 / 8.5 | 16.7 | 107 | 1,036 (942) |

### Analytics, 8 readers

| Rows | System | window ms | top_cost ms | daily_p95 ms | last_20 ms | Queries/s | CPU ms per query | Peak memory MiB (server) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 10,000 | openCacheDB | 3.8 / 8.8 / 11.9 | 6.8 / 12.8 / 16.7 | 6.5 / 12.5 / 15.7 | 5.1 / 10.0 / 13.0 | 1,404 | 2.6 | 195 |
| 10,000 | Valkey | 7.3 / 14.8 / 20.9 | 9.4 / 18.0 / 24.9 | 9.3 / 17.4 / 25.3 | 7.4 / 15.4 / 21.1 | 1,046 | 1.2 | 128 (18) |
| 10,000 | Redis | 6.5 / 10.9 / 13.5 | 8.5 / 13.3 / 14.8 | 8.0 / 13.2 / 15.8 | 6.5 / 10.9 / 12.8 | 1,096 | 1.1 | 129 (18) |
| 10,000 | DuckDB | 2.4 / 6.0 / 8.6 | 3.3 / 6.9 / 8.9 | 3.5 / 7.1 / 9.3 | 3.1 / 6.9 / 8.6 | 2,250 | 1.5 | 152 |
| 10,000 | DuckDB, sorted | 2.4 / 5.8 / 7.8 | 3.2 / 6.7 / 8.2 | 3.4 / 6.8 / 9.7 | 3.0 / 6.6 / 8.6 | 2,353 | 1.5 | 151 |
| 10,000 | PostgreSQL | 0.90 / 3.5 / 4.7 | 1.3 / 3.9 / 5.4 | 1.2 / 3.8 / 5.1 | 1.0 / 3.7 / 5.8 | 4,938 | 0.49 | 975 (881) |
| 100,000 | openCacheDB | 4.2 / 8.0 / 10.1 | 5.5 / 9.9 / 12.8 | 6.3 / 11.1 / 13.8 | 4.6 / 9.0 / 11.7 | 1,391 | 2.7 | 205 |
| 100,000 | Valkey | 77.2 / 123 / 172 | 95.7 / 174 / 184 | 94.1 / 172 / 195 | 71.5 / 138 / 157 | 92.1 | 13.6 | 147 (36) |
| 100,000 | Redis | 65.7 / 111 / 129 | 81.8 / 133 / 138 | 79.9 / 139 / 155 | 69.6 / 111 / 129 | 111 | 11.0 | 147 (37) |
| 100,000 | DuckDB | 3.3 / 9.4 / 12.2 | 5.3 / 11.3 / 14.9 | 6.0 / 12.7 / 15.3 | 5.1 / 11.1 / 15.0 | 1,495 | 2.4 | 156 |
| 100,000 | DuckDB, sorted | 3.0 / 8.7 / 12.5 | 4.6 / 10.5 / 13.7 | 4.9 / 11.2 / 14.8 | 4.4 / 10.3 / 13.2 | 1,745 | 2.1 | 158 |
| 100,000 | PostgreSQL | 0.38 / 4.9 / 7.6 | 2.5 / 7.1 / 10.7 | 5.1 / 10.8 / 14.3 | 2.3 / 7.3 / 10.1 | 2,195 | 1.8 | 978 (883) |
| 500,000 | openCacheDB | 4.9 / 9.6 / 13.1 | 7.6 / 13.6 / 17.4 | 12.5 / 18.9 / 22.7 | 6.2 / 11.2 / 14.7 | 970 | 4.2 | 214 |
| 500,000 | Valkey | 136 / 648 / 726 | 699 / 1,080 / 1,110 | 855 / 1,140 / 1,140 | 92.9 / 928 / 963 | 16.8 | 123 | 229 (118) |
| 500,000 | Redis | 110 / 474 / 665 | 646 / 778 / 882 | 690 / 931 / 933 | 177 / 701 / 778 | 20.3 | 85.7 | 222 (111) |
| 500,000 | DuckDB | 3.1 / 11.9 / 16.4 | 7.0 / 16.4 / 21.2 | 11.3 / 20.1 / 23.9 | 6.0 / 15.3 / 19.5 | 964 | 4.1 | 177 |
| 500,000 | DuckDB, sorted | 3.0 / 10.1 / 13.7 | 5.4 / 12.4 / 15.8 | 9.3 / 17.2 / 20.2 | 4.8 / 12.9 / 17.0 | 1,250 | 3.1 | 172 |
| 500,000 | PostgreSQL | 0.46 / 6.2 / 10.6 | 17.2 / 26.2 / 32.3 | 28.8 / 40.1 / 48.6 | 4.5 / 12.0 / 15.4 | 573 | 7.3 | 997 (903) |
| 2,000,000 | openCacheDB | 4.7 / 8.4 / 12.1 | 13.8 / 20.1 / 24.1 | 35.3 / 45.4 / 53.9 | 12.8 / 19.1 / 22.9 | 472 | 8.9 | 248 |
| 2,000,000 | Valkey | 240 / 243 / 244 | 4,680 / 5,090 / 5,090 | 5,020 / 6,230 / 6,230 | 2.0 / 3,810 / 3,810 | 3.2 | 750 | 575 (465) |
| 2,000,000 | Redis | 126 / 136 / 137 | 3,620 / 3,660 / 3,660 | 3,990 / 4,250 / 4,250 | 1.2 / 2,980 / 3,270 | 4.2 | 551 | 510 (399) |
| 2,000,000 | DuckDB | 1.6 / 13.3 / 17.7 | 17.2 / 29.1 / 36.6 | 33.0 / 47.7 / 52.9 | 2.9 / 15.2 / 20.7 | 516 | 8.1 | 227 |
| 2,000,000 | DuckDB, sorted | 2.0 / 13.2 / 17.5 | 9.2 / 19.5 / 26.0 | 25.4 / 40.0 / 47.0 | 3.6 / 14.8 / 19.3 | 661 | 6.2 | 226 |
| 2,000,000 | PostgreSQL | 1.2 / 10.0 / 15.9 | 73.3 / 96.7 / 105 | 143 / 187 / 210 | 5.3 / 12.5 / 20.0 | 140 | 32.3 | 1,014 (919) |
| 5,000,000 | openCacheDB | 5.8 / 10.3 / 13.0 | 28.5 / 43.3 / 55.9 | 84.8 / 115 / 144 | 27.8 / 41.3 / 50.8 | 211 | 20.6 | 299 |
| 5,000,000 | Valkey | 609 / 776 / 776 | 14,600 / 15,000 / 15,000 | 15,400 / 17,000 / 17,000 | 1.2 / 12,900 / 13,600 | 1.0 | 2,044 | 1,244 (1,133) |
| 5,000,000 | Redis | 335 / 345 / 345 | 9,370 / 13,500 / 13,500 | 11,400 / 14,800 / 14,800 | 1.7 / 9,000 / 9,010 | 1.4 | 1,570 | 1,085 (974) |
| 5,000,000 | DuckDB | 3.6 / 13.5 / 17.4 | 40.7 / 61.1 / 75.1 | 82.5 / 116 / 132 | 3.1 / 14.9 / 22.0 | 238 | 18.0 | 306 |
| 5,000,000 | DuckDB, sorted | 5.4 / 14.2 / 18.9 | 21.3 / 37.7 / 51.8 | 65.5 / 97.6 / 117 | 6.7 / 21.0 / 25.9 | 309 | 13.7 | 303 |
| 5,000,000 | PostgreSQL | 6.6 / 17.0 / 29.8 | 178 / 282 / 396 | 423 / 564 / 658 | 6.0 / 16.1 / 20.8 | 49.3 | 94.4 | 1,137 (1,043) |

### Point reads

| Rows | System | 1 reader ms | 1 reader q/s | 8 readers ms | 8 readers q/s | CPU ms per query |
|---:|---|---:|---:|---:|---:|---:|
| 10,000 | openCacheDB | 1.3 / 1.7 / 1.8 | 712 | 4.4 / 8.9 / 11.8 | 1,905 | 1.7 |
| 10,000 | Valkey | 0.06 / 0.09 / 0.12 | 16,807 | 0.89 / 2.4 / 3.4 | 8,247 | 0.19 |
| 10,000 | Redis | 0.05 / 0.07 / 0.10 | 17,021 | 0.87 / 2.0 / 2.7 | 8,000 | 0.19 |
| 10,000 | DuckDB | 0.71 / 0.88 / 0.99 | 1,444 | 2.0 / 4.2 / 5.6 | 3,509 | 0.90 |
| 10,000 | DuckDB, sorted | 0.70 / 0.85 / 0.95 | 1,384 | 1.9 / 4.1 / 5.5 | 3,509 | 0.88 |
| 10,000 | PostgreSQL | 0.06 / 0.08 / 0.11 | 14,286 | 1.5 / 2.8 / 3.7 | 5,202 | 0.34 |
| 100,000 | openCacheDB | 1.4 / 1.8 / 2.0 | 693 | 3.9 / 7.0 / 9.0 | 1,860 | 1.8 |
| 100,000 | Valkey | 0.06 / 0.08 / 0.10 | 15,873 | 0.84 / 2.0 / 2.8 | 8,264 | 0.18 |
| 100,000 | Redis | 0.06 / 0.07 / 0.09 | 15,873 | 0.78 / 1.8 / 2.5 | 9,050 | 0.17 |
| 100,000 | DuckDB | 1.0 / 1.6 / 1.8 | 903 | 2.8 / 6.1 / 8.3 | 2,778 | 1.1 |
| 100,000 | DuckDB, sorted | 0.91 / 1.2 / 1.7 | 1,087 | 2.5 / 5.6 / 7.3 | 2,941 | 1.1 |
| 100,000 | PostgreSQL | 0.07 / 0.09 / 0.12 | 13,423 | 1.5 / 3.0 / 4.0 | 5,102 | 0.34 |
| 500,000 | openCacheDB | 1.7 / 1.9 / 2.1 | 621 | 4.3 / 7.9 / 10.0 | 1,762 | 2.0 |
| 500,000 | Valkey | 0.06 / 0.07 / 0.10 | 15,564 | 0.80 / 1.9 / 2.5 | 9,132 | 0.17 |
| 500,000 | Redis | 0.06 / 0.07 / 0.10 | 16,000 | 0.78 / 1.8 / 2.5 | 9,456 | 0.16 |
| 500,000 | DuckDB | 0.84 / 1.1 / 1.3 | 1,149 | 2.5 / 5.4 / 7.0 | 2,985 | 1.1 |
| 500,000 | DuckDB, sorted | 0.88 / 1.0 / 1.2 | 1,133 | 2.7 / 5.9 / 7.8 | 2,548 | 1.3 |
| 500,000 | PostgreSQL | 0.07 / 0.09 / 0.11 | 13,289 | 1.5 / 2.9 / 3.9 | 4,988 | 0.35 |
| 2,000,000 | openCacheDB | 1.7 / 2.3 / 2.6 | 558 | 4.7 / 8.9 / 11.4 | 1,515 | 2.3 |
| 2,000,000 | Valkey | 0.06 / 0.08 / 0.12 | 15,504 | 0.81 / 1.9 / 2.7 | 8,850 | 0.18 |
| 2,000,000 | Redis | 0.05 / 0.07 / 0.10 | 16,598 | 0.77 / 1.8 / 2.6 | 9,456 | 0.16 |
| 2,000,000 | DuckDB | 0.98 / 1.2 / 1.4 | 1,036 | 2.5 / 5.5 / 7.5 | 2,740 | 1.1 |
| 2,000,000 | DuckDB, sorted | 0.88 / 1.1 / 1.3 | 1,064 | 2.9 / 6.3 / 8.2 | 2,454 | 1.3 |
| 2,000,000 | PostgreSQL | 0.07 / 0.09 / 0.12 | 13,245 | 1.4 / 2.9 / 4.1 | 5,083 | 0.35 |
| 5,000,000 | openCacheDB | 2.1 / 2.7 / 3.3 | 471 | 4.9 / 9.2 / 12.1 | 1,544 | 2.3 |
| 5,000,000 | Valkey | 0.06 / 0.09 / 0.12 | 15,209 | 0.92 / 2.2 / 3.2 | 7,782 | 0.21 |
| 5,000,000 | Redis | 0.07 / 0.09 / 0.12 | 13,841 | 0.84 / 2.0 / 2.8 | 7,905 | 0.20 |
| 5,000,000 | DuckDB | 0.90 / 1.3 / 1.6 | 1,058 | 3.1 / 6.9 / 9.1 | 2,222 | 1.4 |
| 5,000,000 | DuckDB, sorted | 1.1 / 1.5 / 1.7 | 885 | 3.6 / 8.8 / 11.6 | 2,000 | 1.7 |
| 5,000,000 | PostgreSQL | 0.07 / 0.11 / 0.16 | 11,765 | 1.6 / 3.5 / 4.8 | 4,242 | 0.42 |

### Reads by 8 readers during ingest

| Rows | System | window ms | top_cost ms | daily_p95 ms | last_20 ms | point ms | Queries/s | Peak memory MiB (server) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 10,000 | openCacheDB | 3.4 / 9.1 / 13.3 | 7.1 / 13.5 / 17.3 | 7.5 / 14.4 / 18.5 | 5.1 / 10.9 / 15.2 | 4.5 / 9.7 / 13.6 | 1,315 | 303 |
| 10,000 | Valkey | 30.9 / 122 / 150 | 52.5 / 138 / 186 | 52.0 / 137 / 182 | 33.9 / 120 / 154 | 31.5 / 124 / 157 | 154 | 271 (48) |
| 10,000 | Redis | 32.6 / 108 / 147 | 40.9 / 130 / 175 | 44.1 / 138 / 192 | 32.3 / 111 / 150 | 33.6 / 108 / 147 | 172 | 274 (51) |
| 10,000 | DuckDB | 2.1 / 6.9 / 9.6 | 6.3 / 13.5 / 17.8 | 6.3 / 12.9 / 17.1 | 6.6 / 13.9 / 18.2 | 1.6 / 6.5 / 9.7 | 1,546 | 283 |
| 10,000 | PostgreSQL | 0.22 / 3.5 / 6.0 | 2.2 / 6.5 / 9.7 | 3.5 / 10.8 / 15.3 | 1.7 / 6.6 / 9.7 | 0.46 / 3.9 / 6.5 | 3,308 | 1,084 (890) |
| 100,000 | openCacheDB | 4.6 / 10.1 / 13.9 | 7.0 / 13.7 / 18.1 | 8.4 / 15.1 / 19.5 | 5.0 / 11.0 / 16.0 | 4.6 / 9.8 / 13.4 | 1,247 | 285 |
| 100,000 | Valkey | 79.5 / 191 / 249 | 125 / 249 / 298 | 139 / 253 / 299 | 87.2 / 203 / 256 | 73.4 / 186 / 233 | 74.1 | 271 (52) |
| 100,000 | Redis | 68.9 / 153 / 218 | 102 / 185 / 229 | 106 / 186 / 272 | 73.0 / 152 / 196 | 67.3 / 153 / 194 | 93.0 | 273 (55) |
| 100,000 | DuckDB | 2.6 / 8.5 / 11.7 | 7.8 / 15.2 / 19.2 | 8.1 / 15.2 / 19.4 | 8.0 / 15.8 / 19.8 | 2.0 / 7.8 / 11.1 | 1,268 | 285 |
| 100,000 | PostgreSQL | 0.23 / 5.1 / 9.1 | 5.0 / 12.6 / 17.2 | 9.7 / 19.7 / 24.9 | 3.6 / 9.8 / 14.0 | 0.42 / 6.1 / 9.9 | 1,715 | 1,085 (896) |
| 500,000 | openCacheDB | 4.5 / 9.8 / 13.4 | 8.8 / 15.1 / 19.4 | 14.1 / 21.3 / 26.2 | 6.5 / 12.7 / 17.4 | 4.6 / 10.0 / 13.5 | 973 | 295 |
| 500,000 | Valkey | 157 / 768 / 1,060 | 626 / 1,080 / 1,140 | 741 / 1,170 / 1,240 | 298 / 886 / 1,080 | 129 / 599 / 914 | 17.5 | 348 (125) |
| 500,000 | Redis | 191 / 577 / 674 | 457 / 848 / 883 | 482 / 882 / 953 | 236 / 660 / 779 | 192 / 480 / 623 | 22.5 | 346 (122) |
| 500,000 | DuckDB | 1.7 / 10.3 / 14.7 | 10.0 / 18.8 / 22.9 | 13.1 / 22.3 / 26.9 | 8.7 / 17.8 / 22.6 | 1.1 / 9.3 / 13.7 | 1,013 | 302 |
| 500,000 | PostgreSQL | 0.34 / 3.4 / 8.0 | 20.1 / 28.2 / 36.0 | 34.0 / 47.0 / 55.2 | 4.6 / 11.7 / 17.6 | 0.21 / 6.2 / 11.7 | 633 | 1,100 (911) |
| 2,000,000 | openCacheDB | 4.9 / 9.5 / 13.3 | 16.6 / 24.2 / 28.6 | 38.4 / 50.6 / 59.3 | 14.2 / 22.3 / 27.4 | 4.8 / 10.2 / 14.0 | 500 | 324 |
| 2,000,000 | Valkey | 182 / 1,350 / 2,300 | 3,980 / 5,260 / 5,870 | 5,020 / 6,100 / 6,110 | 9.4 / 3,810 / 5,440 | 7.7 / 124 / 676 | 3.9 | 692 (467) |
| 2,000,000 | Redis | 125 / 1,470 / 2,230 | 3,280 / 4,100 / 4,100 | 3,340 / 4,090 / 4,090 | 11.0 / 3,200 / 3,750 | 23.0 / 1,860 / 2,200 | 5.5 | 624 (399) |
| 2,000,000 | DuckDB | 1.6 / 14.1 / 22.2 | 20.7 / 33.9 / 42.2 | 35.5 / 51.8 / 60.2 | 9.1 / 22.4 / 28.8 | 1.1 / 12.2 / 17.9 | 530 | 341 |
| 2,000,000 | PostgreSQL | 1.0 / 6.9 / 10.0 | 74.2 / 111 / 129 | 167 / 206 / 219 | 5.3 / 13.4 / 20.1 | 1.3 / 9.4 / 12.9 | 157 | 1,126 (929) |
| 5,000,000 | openCacheDB | 5.7 / 10.8 / 15.5 | 31.3 / 51.8 / 62.2 | 86.8 / 124 / 143 | 29.6 / 50.3 / 61.7 | 5.4 / 11.4 / 16.7 | 238 | 368 |
| 5,000,000 | Valkey | 489 / 676 / 677 | 12,100 / 13,300 / 13,300 | 14,800 / 17,700 / 17,700 | 10.6 / 11,400 / 15,500 | 5.3 / 14.3 / 15.0 | 1.5 | 1,355 (1,130) |
| 5,000,000 | Redis | 393 / 507 / 508 | 11,200 / 11,600 / 11,600 | 12,000 / 12,900 / 12,900 | 9.4 / 10,200 / 10,200 | 5.3 / 10.5 / 11.8 | 1.7 | 1,187 (970) |
| 5,000,000 | DuckDB | 2.3 / 15.0 / 21.4 | 45.3 / 69.3 / 82.4 | 87.2 / 121 / 139 | 10.3 / 22.9 / 32.3 | 1.1 / 12.4 / 18.0 | 254 | 413 |
| 5,000,000 | PostgreSQL | 2.5 / 13.1 / 20.1 | 186 / 321 / 450 | 468 / 645 / 695 | 5.4 / 19.1 / 28.5 | 1.3 / 11.9 / 15.7 | 55.4 | 1,222 (1,036) |

### Writes during these reads

| Rows | System | Commit ms p50 / p95 / p99 | Rows/s reached |
|---:|---|---:|---:|
| 10,000 | openCacheDB | 2.5 / 6.5 / 10.3 | 20,126 |
| 10,000 | Valkey | 1,100 / 7,620 / 8,750 | 9,193 |
| 10,000 | Redis | 1,060 / 7,410 / 8,420 | 9,693 |
| 10,000 | DuckDB | 9.2 / 16.8 / 24.4 | 20,101 |
| 10,000 | PostgreSQL | 10.5 / 20.6 / 29.1 | 20,075 |
| 100,000 | openCacheDB | 2.8 / 8.0 / 10.9 | 20,126 |
| 100,000 | Valkey | 5,580 / 11,500 / 12,200 | 5,120 |
| 100,000 | Redis | 4,560 / 10,900 / 11,700 | 5,562 |
| 100,000 | DuckDB | 10.2 / 19.8 / 24.1 | 20,101 |
| 100,000 | PostgreSQL | 13.7 / 25.6 / 33.1 | 20,101 |
| 500,000 | openCacheDB | 4.0 / 9.6 / 12.6 | 20,126 |
| 500,000 | Valkey | 8,740 / 16,000 / 17,200 | 1,124 |
| 500,000 | Redis | 8,430 / 15,400 / 15,700 | 1,317 |
| 500,000 | DuckDB | 10.5 / 22.2 / 29.8 | 20,101 |
| 500,000 | PostgreSQL | 12.6 / 25.3 / 34.3 | 20,101 |
| 2,000,000 | openCacheDB | 4.9 / 10.1 / 14.6 | 20,101 |
| 2,000,000 | Valkey | 11,300 / 20,800 / 20,800 | 196 |
| 2,000,000 | Redis | 14,000 / 21,500 / 21,600 | 329 |
| 2,000,000 | DuckDB | 9.7 / 23.7 / 33.9 | 20,101 |
| 2,000,000 | PostgreSQL | 13.3 / 31.9 / 49.1 | 20,101 |
| 5,000,000 | openCacheDB | 4.9 / 9.4 / 13.5 | 20,101 |
| 5,000,000 | Valkey | 27,400 / 31,700 / 31,700 | 73 |
| 5,000,000 | Redis | 23,500 / 23,700 / 23,700 | 85 |
| 5,000,000 | DuckDB | 8.7 / 21.9 / 36.0 | 20,101 |
| 5,000,000 | PostgreSQL | 16.7 / 44.0 / 61.7 | 20,101 |

### openCacheDB: seeing new rows

| Rows | Nothing new, µs p50 / p95 / p99 | New batch, ms p50 / p95 / p99 | For comparison: opening a scope, ms |
|---:|---:|---:|---:|
| 10,000 | 6 / 23 / 51 | 3.2 / 4.4 / 29.8 | 18.9 / 26.8 / 30.4 |
| 100,000 | 6 / 30 / 57 | 3.3 / 4.1 / 4.8 | 18.0 / 31.4 / 34.1 |
| 500,000 | 5 / 28 / 47 | 3.1 / 4.7 / 30.2 | 16.9 / 20.2 / 21.4 |
| 2,000,000 | 6 / 29 / 50 | 3.1 / 4.5 / 31.2 | 17.5 / 19.4 / 22.1 |
| 5,000,000 | 6 / 30 / 49 | 3.2 / 4.8 / 25.8 | 21.9 / 33.3 / 40.7 |

### Updates of single rows

| Rows | System | 1 client ms | 1 client updates/s | 8 clients ms | 8 clients updates/s |
|---:|---|---:|---:|---:|---:|
| 10,000 | Valkey | 0.15 / 0.21 / 0.31 | 6,273 | 0.99 / 2.5 / 3.5 | 6,453 |
| 10,000 | Redis | 0.15 / 0.20 / 0.31 | 6,092 | 0.97 / 2.4 / 3.4 | 6,847 |
| 10,000 | DuckDB | 1.1 / 1.9 / 2.4 | 875 | 2.9 / 5.9 / 8.2 | 2,545 |
| 10,000 | PostgreSQL | 0.12 / 0.16 / 0.22 | 7,808 | 1.6 / 3.2 / 4.3 | 4,741 |
| 100,000 | Valkey | 0.15 / 0.23 / 0.36 | 6,451 | 1.0 / 2.9 / 4.2 | 7,195 |
| 100,000 | Redis | 0.16 / 0.25 / 0.37 | 6,132 | 1.1 / 2.9 / 4.0 | 6,270 |
| 100,000 | DuckDB | 1.1 / 1.4 / 1.9 | 828 | 2.8 / 6.3 / 8.7 | 2,613 |
| 100,000 | PostgreSQL | 0.12 / 0.18 / 0.28 | 7,127 | 1.7 / 3.8 / 5.2 | 4,101 |
| 500,000 | Valkey | 0.15 / 0.23 / 0.35 | 6,086 | 1.0 / 2.6 / 3.7 | 6,312 |
| 500,000 | Redis | 0.15 / 0.20 / 0.29 | 6,388 | 0.96 / 2.4 / 3.4 | 6,862 |
| 500,000 | DuckDB | 1.0 / 1.3 / 1.6 | 907 | 2.9 / 5.7 / 7.4 | 2,423 |
| 500,000 | PostgreSQL | 0.12 / 0.17 / 0.23 | 7,670 | 1.5 / 3.2 / 4.4 | 5,154 |
| 2,000,000 | Valkey | 0.14 / 0.19 / 0.26 | 6,512 | 0.89 / 2.2 / 3.1 | 7,798 |
| 2,000,000 | Redis | 0.14 / 0.20 / 0.28 | 6,297 | 0.98 / 2.5 / 3.5 | 6,870 |
| 2,000,000 | DuckDB | 1.1 / 1.4 / 2.2 | 875 | 2.9 / 6.0 / 8.0 | 2,611 |
| 2,000,000 | PostgreSQL | 0.12 / 0.19 / 0.28 | 7,545 | 1.5 / 3.4 / 4.7 | 4,717 |
| 5,000,000 | Valkey | 0.15 / 0.21 / 0.33 | 6,417 | 1.0 / 2.7 / 4.0 | 6,257 |
| 5,000,000 | Redis | 0.15 / 0.21 / 0.32 | 6,087 | 1.1 / 3.0 / 4.4 | 5,893 |
| 5,000,000 | DuckDB | 1.2 / 2.0 / 2.4 | 726 | 3.6 / 7.5 / 10.0 | 1,777 |
| 5,000,000 | PostgreSQL | 0.14 / 0.23 / 0.34 | 6,308 | 1.6 / 3.8 / 5.4 | 4,487 |

### Join of three tables over all tenants

| Rows | System | ms p50 / p95 / p99 | CPU ms per query |
|---:|---|---:|---:|
| 10,000 | DuckDB | 4.4 / 5.0 / 10.0 | 7.5 |
| 10,000 | PostgreSQL | 14.8 / 17.5 / 20.3 | 28.2 |
| 100,000 | DuckDB | 5.3 / 7.6 / 13.2 | 10.6 |
| 100,000 | PostgreSQL | 21.5 / 31.7 / 36.4 | 43.8 |
| 500,000 | DuckDB | 5.4 / 8.8 / 16.2 | 14.5 |
| 500,000 | PostgreSQL | 30.6 / 34.5 / 39.8 | 86.2 |
| 2,000,000 | DuckDB | 10.1 / 16.0 / 33.4 | 33.7 |
| 2,000,000 | PostgreSQL | 79.8 / 93.0 / 107 | 241 |
| 5,000,000 | DuckDB | 20.6 / 29.7 / 43.7 | 73.7 |
| 5,000,000 | PostgreSQL | 166 / 208 / 242 | 519 |

### This machine

| What | Measured |
|---|---:|
| Sequential write, 4 threads | 2.2 GB/s |
| Sequential read, 4 threads | 2.5 GB/s |
| Random 4 KiB reads, 32 threads | 39,800 /s |
| Random 4 KiB read, one at a time | 0.04 ms |
| 64 KiB append + fdatasync | 0.19 ms |
| 64 KiB overwrite + fdatasync | 0.09 ms |
| The same, 4 threads | 15,400 /s |
| Memory read, 1 core | 12.7 GB/s |
| Memory read, 4 cores | 57.5 GB/s |
| Memory copy, 4 cores | 20.2 GB/s |
| Unix socket round trip | 21.7 µs |

### Writing against the limit

Commit limit: 15.4 million rows/s. Smallest size: 2.9 bytes per row; CSV: 53.6.

| Rows | System | Confirmed: share of commit limit | Bytes written per row | Disk limit at that, million rows/s | Settled: share of disk limit | Bytes per row at rest | Share of smallest size |
|---:|---|---:|---:|---:|---:|---:|---:|
| 10,000 | openCacheDB | 3.3% | 3,489 | 0.6 | 43.0% | 9.5 | 30% |
| 10,000 | openCacheDB, columns | 4.8% | 3,489 | 0.6 | 52.1% | 9.5 | 30% |
| 10,000 | Valkey | 3.4% | 285 | 7.9 | 1.0% | 103.8 | 3% |
| 10,000 | Valkey, everysec | no fsync per commit | 278 | 8.1 | 3.2% | 103.8 | 3% |
| 10,000 | Redis | 2.8% | 287 | 7.8 | 0.9% | 103.8 | 3% |
| 10,000 | Redis, everysec | no fsync per commit | 280 | 8.0 | 0.9% | 103.8 | 3% |
| 10,000 | DuckDB | 4.6% | 150 | 14.9 | 3.3% | 53.7 | 5% |
| 10,000 | PostgreSQL | 4.2% | 362 | 6.2 | 4.3% | 153.2 | 2% |
| 100,000 | openCacheDB | 20.7% | 418 | 5.4 | 30.8% | 5.1 | 57% |
| 100,000 | openCacheDB, columns | 24.1% | 418 | 5.4 | 31.0% | 5.1 | 57% |
| 100,000 | Valkey | 2.7% | 266 | 8.4 | 3.2% | 95.6 | 3% |
| 100,000 | Valkey, everysec | no fsync per commit | 258 | 8.7 | 3.1% | 95.6 | 3% |
| 100,000 | Redis | 2.5% | 267 | 8.4 | 3.1% | 95.6 | 3% |
| 100,000 | Redis, everysec | no fsync per commit | 258 | 8.7 | 4.0% | 95.6 | 3% |
| 100,000 | DuckDB | 7.1% | 109 | 20.5 | 3.8% | 15.9 | 18% |
| 100,000 | PostgreSQL | 4.3% | 356 | 6.3 | 6.7% | 160.9 | 2% |
| 500,000 | openCacheDB | 35.9% | 218 | 10.3 | 15.6% | 4.6 | 62% |
| 500,000 | openCacheDB, columns | 37.2% | 218 | 10.3 | 16.3% | 4.6 | 62% |
| 500,000 | Valkey | 2.4% | 350 | 6.4 | 4.4% | 97.1 | 3% |
| 500,000 | Valkey, everysec | no fsync per commit | 347 | 6.5 | 4.4% | 97.1 | 3% |
| 500,000 | Redis | 2.3% | 355 | 6.3 | 4.2% | 97.1 | 3% |
| 500,000 | Redis, everysec | no fsync per commit | 345 | 6.5 | 4.5% | 97.1 | 3% |
| 500,000 | DuckDB | 5.9% | 115 | 19.5 | 4.0% | 19.4 | 15% |
| 500,000 | PostgreSQL | 5.1% | 356 | 6.3 | 10.0% | 161.7 | 2% |
| 2,000,000 | openCacheDB | 34.4% | 127 | 17.6 | 10.7% | 4.5 | 63% |
| 2,000,000 | openCacheDB, columns | 35.6% | 127 | 17.6 | 10.6% | 4.5 | 63% |
| 2,000,000 | Valkey | 2.0% | 432 | 5.2 | 4.7% | 102.2 | 3% |
| 2,000,000 | Valkey, everysec | no fsync per commit | 422 | 5.3 | 4.8% | 102.2 | 3% |
| 2,000,000 | Redis | 1.9% | 426 | 5.3 | 4.3% | 102.2 | 3% |
| 2,000,000 | Redis, everysec | no fsync per commit | 430 | 5.2 | 4.4% | 102.2 | 3% |
| 2,000,000 | DuckDB | 6.0% | 114 | 19.6 | 4.2% | 20.8 | 14% |
| 2,000,000 | PostgreSQL | 4.6% | 355 | 6.3 | 9.9% | 161.9 | 2% |
| 5,000,000 | openCacheDB | 34.0% | 103 | 21.8 | 9.0% | 4.5 | 63% |
| 5,000,000 | openCacheDB, columns | 36.2% | 102 | 21.9 | 9.4% | 4.5 | 63% |
| 5,000,000 | Valkey | 1.7% | 413 | 5.4 | 4.1% | 102.6 | 3% |
| 5,000,000 | Valkey, everysec | no fsync per commit | 418 | 5.4 | 4.8% | 102.6 | 3% |
| 5,000,000 | Redis | 1.8% | 412 | 5.4 | 4.3% | 102.6 | 3% |
| 5,000,000 | Redis, everysec | no fsync per commit | 427 | 5.2 | 5.4% | 102.6 | 3% |
| 5,000,000 | DuckDB | 5.0% | 113 | 19.9 | 3.6% | 19.0 | 15% |
| 5,000,000 | PostgreSQL | 4.2% | 355 | 6.3 | 9.5% | 161.9 | 2% |

### Reading against the limit

| Rows | System | Memory limit, q/s | Analytics reached, q/s | Share | Empty query, q/s | Analytics: share of empty query | Point read: share of empty query |
|---:|---|---:|---:|---:|---:|---:|---:|
| 10,000 | openCacheDB | 12,527,233 | 1,404 | 0.01% | 2,500 | 56.1% | 76% |
| 10,000 | Valkey | 12,527,233 | 1,046 | 0.01% | 8,639 | 12.1% | 95% |
| 10,000 | Redis | 12,527,233 | 1,096 | 0.01% | 7,648 | 14.3% | 105% |
| 10,000 | DuckDB | 12,527,233 | 2,250 | 0.02% | 5,063 | 44.4% | 69% |
| 10,000 | DuckDB, sorted | 12,527,233 | 2,353 | 0.02% | 5,063 | 46.5% | 69% |
| 10,000 | PostgreSQL | 12,527,233 | 4,938 | 0.04% | 5,666 | 87.2% | 92% |
| 100,000 | openCacheDB | 1,272,846 | 1,391 | 0.11% | 2,484 | 56.0% | 75% |
| 100,000 | Valkey | 1,272,846 | 92.1 | 0.01% | 9,009 | 1.0% | 92% |
| 100,000 | Redis | 1,272,846 | 111 | 0.01% | 9,302 | 1.2% | 97% |
| 100,000 | DuckDB | 1,272,846 | 1,495 | 0.12% | 4,224 | 35.4% | 66% |
| 100,000 | DuckDB, sorted | 1,272,846 | 1,745 | 0.14% | 4,224 | 41.3% | 70% |
| 100,000 | PostgreSQL | 1,272,846 | 2,195 | 0.17% | 4,848 | 45.3% | 105% |
| 500,000 | openCacheDB | 254,933 | 970 | 0.38% | 3,077 | 31.5% | 57% |
| 500,000 | Valkey | 254,933 | 16.8 | 0.01% | 9,901 | 0.2% | 92% |
| 500,000 | Redis | 254,933 | 20.3 | 0.01% | 9,852 | 0.2% | 96% |
| 500,000 | DuckDB | 254,933 | 964 | 0.38% | 5,319 | 18.1% | 56% |
| 500,000 | DuckDB, sorted | 254,933 | 1,250 | 0.49% | 5,319 | 23.5% | 48% |
| 500,000 | PostgreSQL | 254,933 | 573 | 0.22% | 5,420 | 10.6% | 92% |
| 2,000,000 | openCacheDB | 63,750 | 472 | 0.74% | 2,703 | 17.5% | 56% |
| 2,000,000 | Valkey | 63,750 | 3.2 | 0.01% | 8,989 | 0.0% | 98% |
| 2,000,000 | Redis | 63,750 | 4.2 | 0.01% | 9,412 | 0.0% | 100% |
| 2,000,000 | DuckDB | 63,750 | 516 | 0.81% | 5,270 | 9.8% | 52% |
| 2,000,000 | DuckDB, sorted | 63,750 | 661 | 1.04% | 5,270 | 12.5% | 47% |
| 2,000,000 | PostgreSQL | 63,750 | 140 | 0.22% | 4,920 | 2.8% | 103% |
| 5,000,000 | openCacheDB | 25,502 | 211 | 0.83% | 2,286 | 9.2% | 68% |
| 5,000,000 | Valkey | 25,502 | 1.0 | 0.00% | 7,782 | 0.0% | 100% |
| 5,000,000 | Redis | 25,502 | 1.4 | 0.01% | 8,299 | 0.0% | 95% |
| 5,000,000 | DuckDB | 25,502 | 238 | 0.93% | 3,604 | 6.6% | 62% |
| 5,000,000 | DuckDB, sorted | 25,502 | 309 | 1.21% | 3,604 | 8.6% | 56% |
| 5,000,000 | PostgreSQL | 25,502 | 49.3 | 0.19% | 4,790 | 1.0% | 89% |
