# Benchmark: point reads, updates and visibility

`bench/point.py` compares openCacheDB with RocksDB, Valkey, Redis, DuckDB and PostgreSQL on keyed rows. All six run on the
same machine, with the same rows, **under the same compiled Rust program** ([`native/`](native)). No system is measured
through Python, except openCacheDB's own binding and SQL reader, which are marked. The first benchmark, without keys, is in
[`README.md`](README.md).

## Result

Medians of 3 runs. For Valkey and Redis each cell shows the better of two settings, 1 or 3 I/O threads.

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

**In process or behind a socket decides most of the read gap.** openCacheDB, RocksDB and DuckDB are libraries: a read is a
function call. Valkey, Redis and PostgreSQL are servers: a read is a round trip through the kernel. The like-for-like
opponent of openCacheDB is **RocksDB**. A service in front of openCacheDB would pay for a socket too.

**Where openCacheDB loses**

- **Visibility and writing against RocksDB.** A package of 1,000 rows is visible after 1.12 ms, in RocksDB after 0.97 ms.
  RocksDB confirms 1.96 million rows/s against 1.33 million. Once the rows are in their final files, both have needed about
  the same time.
- **Single upserts.** Redis with 3 I/O threads and RocksDB are faster with 8 clients. With weaker durability, RocksDB,
  Valkey, Redis and PostgreSQL are 3 to 13 times as fast; openCacheDB has no such setting.
- **Memory.** Its index holds every row, 90 bytes each here. RocksDB serves the same reads with about half the memory.
- **SQL before compaction.** 58.2 ms against 4.0 ms in DuckDB. After `compact` it is 4.9 ms.
- **Keys cost write speed.** openCacheDB's own append path without keys writes 3 times as fast.

**Targets**

| Target, p50 | Measured at 100,000 / 1,000,000 rows | |
|---|---:|---|
| Point read in Rust below 0.05 ms | 0.0002 / 0.0005 ms | met |
| Point read in Python below 0.15 ms | 0.0010 / 0.0013 ms | met |
| A confirmed package is readable below 1 ms, Rust | 0.0013 / 0.0014 ms | met |
| A package of 1,000 rows, sent to visible, below 1 ms, Rust | 1.171 / 1.122 ms | **missed** |
| The same in Python | 1.541 / 1.567 ms | **missed** |

## What the numbers do not say

- **fsync is cheap on this disk.** The file system is mounted with `nobarrier`; one fsync takes about 0.07 ms. On a disk that
  really flushes, every durable write takes longer, in all systems, and the order may change.
- **Only one process can open an openCacheDB, RocksDB or DuckDB store for writing.** The three servers serve many.
- **8 clients share 4 cores with the servers.** Servers on a machine of their own would answer more requests.
- **Everything fits in memory.** RocksDB, DuckDB and PostgreSQL also work with data larger than that. openCacheDB refuses new
  rows once its index is full.
- **DuckDB is an analytical database.** Point reads and upserts are not what it is made for; SQL is.
- **Rows are generated**, with 10 tenants and short ids. Longer ids and values need more memory per row.
- **SQL in openCacheDB is asked from Python**, because its reader exists only there. DuckDB and PostgreSQL are asked from Rust.
- **Three runs on a shared VM.** Differences of a few percent mean nothing.

## All tables

*in process*: a library inside the client. *socket*: a server behind a Unix socket. A write is confirmed after fsync, unless the
name says otherwise: `no fsync`, `everysec` and `synchronous_commit off` may lose the last moments when the machine fails.

### Point reads, 1 client

| Rows | System | Where | ms p50 / p95 / p99 | Reads/s |
|---:|---|---|---:|---:|
| 100,000 | openCacheDB | in process | 0.0002 / 0.0005 / 0.0008 | 2,082,816 |
| 100,000 | RocksDB | in process | 0.0016 / 0.0029 / 0.0036 | 488,173 |
| 100,000 | DuckDB | in process | 1.5647 / 2.3101 / 2.4740 | 646 |
| 100,000 | Valkey | socket | 0.0381 / 0.0581 / 0.0794 | 24,626 |
| 100,000 | Valkey, 3 I/O threads | socket | 0.0397 / 0.0556 / 0.0794 | 23,384 |
| 100,000 | Redis | socket | 0.0346 / 0.0504 / 0.0722 | 26,339 |
| 100,000 | Redis, 3 I/O threads | socket | 0.0627 / 0.0865 / 0.1362 | 15,032 |
| 100,000 | PostgreSQL | socket | 0.0566 / 0.0814 / 0.1111 | 16,528 |
| 1,000,000 | openCacheDB | in process | 0.0005 / 0.0008 / 0.0010 | 1,382,528 |
| 1,000,000 | RocksDB | in process | 0.0024 / 0.0034 / 0.0044 | 368,846 |
| 1,000,000 | DuckDB | in process | 1.6957 / 2.3757 / 2.7034 | 570 |
| 1,000,000 | Valkey | socket | 0.0361 / 0.0494 / 0.0701 | 26,136 |
| 1,000,000 | Valkey, 3 I/O threads | socket | 0.0392 / 0.0545 / 0.0753 | 23,964 |
| 1,000,000 | Redis | socket | 0.0346 / 0.0463 / 0.0722 | 26,536 |
| 1,000,000 | Redis, 3 I/O threads | socket | 0.0586 / 0.0835 / 0.1244 | 15,510 |
| 1,000,000 | PostgreSQL | socket | 0.0561 / 0.0845 / 0.1172 | 16,734 |

### Point reads, 8 clients

| Rows | System | Where | ms p50 / p95 / p99 | Reads/s |
|---:|---|---|---:|---:|
| 100,000 | openCacheDB | in process | 0.0003 / 0.0004 / 0.0005 | 7,567,572 |
| 100,000 | RocksDB | in process | 0.0017 / 0.0029 / 0.0043 | 1,727,471 |
| 100,000 | DuckDB | in process | 2.3101 / 7.8316 / 10.1580 | 2,249 |
| 100,000 | Valkey | socket | 0.1546 / 0.2591 / 0.3174 | 48,469 |
| 100,000 | Valkey, 3 I/O threads | socket | 0.0753 / 0.1444 / 0.2222 | 94,321 |
| 100,000 | Redis | socket | 0.1362 / 0.2283 / 0.2888 | 51,477 |
| 100,000 | Redis, 3 I/O threads | socket | 0.1050 / 0.2202 / 0.3420 | 67,584 |
| 100,000 | PostgreSQL | socket | 0.0351 / 0.0722 / 0.1142 | 183,258 |
| 1,000,000 | openCacheDB | in process | 0.0005 / 0.0008 / 0.0010 | 5,180,594 |
| 1,000,000 | RocksDB | in process | 0.0023 / 0.0037 / 0.0050 | 1,354,197 |
| 1,000,000 | DuckDB | in process | 2.3101 / 8.2248 / 10.2890 | 2,089 |
| 1,000,000 | Valkey | socket | 0.1526 / 0.2447 / 0.2929 | 49,971 |
| 1,000,000 | Valkey, 3 I/O threads | socket | 0.0712 / 0.1403 / 0.2243 | 96,982 |
| 1,000,000 | Redis | socket | 0.1567 / 0.2550 / 0.3051 | 49,266 |
| 1,000,000 | Redis, 3 I/O threads | socket | 0.1029 / 0.2202 / 0.3215 | 68,457 |
| 1,000,000 | PostgreSQL | socket | 0.0392 / 0.0814 / 0.1285 | 163,435 |

### Reads of 100 keys per request, 1 client

| Rows | System | Where | ms p50 / p95 / p99 | Rows/s |
|---:|---|---|---:|---:|
| 100,000 | openCacheDB | in process | 0.022 / 0.034 / 0.046 | 2,197,950 |
| 100,000 | RocksDB | in process | 0.117 / 0.179 / 0.216 | 654,367 |
| 100,000 | DuckDB | in process | 3.260 / 4.620 / 5.079 | 27,867 |
| 100,000 | Valkey | socket | 0.119 / 0.159 / 0.224 | 653,617 |
| 100,000 | Valkey, 3 I/O threads | socket | 0.122 / 0.163 / 0.251 | 639,600 |
| 100,000 | Redis | socket | 0.105 / 0.140 / 0.196 | 735,313 |
| 100,000 | Redis, 3 I/O threads | socket | 0.153 / 0.243 / 0.440 | 507,925 |
| 100,000 | PostgreSQL | socket | 0.545 / 0.782 / 0.913 | 169,099 |
| 1,000,000 | openCacheDB | in process | 0.057 / 0.077 / 0.093 | 1,091,700 |
| 1,000,000 | RocksDB | in process | 0.200 / 0.281 / 0.317 | 415,479 |
| 1,000,000 | DuckDB | in process | 15.532 / 23.724 / 25.035 | 5,598 |
| 1,000,000 | Valkey | socket | 0.127 / 0.177 / 0.264 | 604,220 |
| 1,000,000 | Valkey, 3 I/O threads | socket | 0.132 / 0.175 / 0.251 | 594,920 |
| 1,000,000 | Redis | socket | 0.101 / 0.136 / 0.173 | 757,812 |
| 1,000,000 | Redis, 3 I/O threads | socket | 0.153 / 0.228 / 0.416 | 517,274 |
| 1,000,000 | PostgreSQL | socket | 0.602 / 0.864 / 1.004 | 147,271 |

### Reads of 100 keys per request, 8 clients

| Rows | System | Where | ms p50 / p95 / p99 | Rows/s |
|---:|---|---|---:|---:|
| 100,000 | openCacheDB | in process | 0.026 / 0.036 / 0.061 | 7,162,907 |
| 100,000 | RocksDB | in process | 0.157 / 0.241 / 4.227 | 2,121,227 |
| 100,000 | DuckDB | in process | 7.373 / 12.517 / 14.352 | 107,895 |
| 100,000 | Valkey | socket | 0.309 / 0.545 / 0.709 | 2,213,083 |
| 100,000 | Valkey, 3 I/O threads | socket | 0.358 / 0.643 / 1.089 | 1,874,875 |
| 100,000 | Redis | socket | 0.257 / 0.444 / 0.569 | 2,563,181 |
| 100,000 | Redis, 3 I/O threads | socket | 0.342 / 0.741 / 0.979 | 1,894,771 |
| 100,000 | PostgreSQL | socket | 0.979 / 1.712 / 2.277 | 772,782 |
| 1,000,000 | openCacheDB | in process | 0.057 / 0.077 / 4.080 | 4,520,544 |
| 1,000,000 | RocksDB | in process | 0.200 / 0.461 / 4.293 | 1,644,504 |
| 1,000,000 | DuckDB | in process | 33.161 / 49.545 / 56.361 | 21,843 |
| 1,000,000 | Valkey | socket | 0.453 / 0.700 / 0.889 | 1,557,883 |
| 1,000,000 | Valkey, 3 I/O threads | socket | 0.494 / 0.692 / 1.204 | 1,477,021 |
| 1,000,000 | Redis | socket | 0.297 / 0.469 / 0.627 | 2,342,581 |
| 1,000,000 | Redis, 3 I/O threads | socket | 0.449 / 0.889 / 1.139 | 1,512,045 |
| 1,000,000 | PostgreSQL | socket | 1.221 / 2.073 / 4.112 | 621,783 |

### Single upserts, 1 client

| Rows | System | Where | ms p50 / p95 / p99 | Upserts/s |
|---:|---|---|---:|---:|
| 100,000 | openCacheDB | in process | 0.082 / 0.206 / 0.444 | 9,196 |
| 100,000 | RocksDB | in process | 0.093 / 0.222 / 0.485 | 8,369 |
| 100,000 | DuckDB | in process | 3.850 / 4.817 / 5.800 | 256 |
| 100,000 | Valkey | socket | 0.169 / 0.465 / 0.905 | 4,546 |
| 100,000 | Valkey, 3 I/O threads | socket | 0.157 / 0.330 / 0.586 | 5,299 |
| 100,000 | Redis | socket | 0.140 / 0.358 / 0.651 | 5,550 |
| 100,000 | Redis, 3 I/O threads | socket | 0.191 / 0.440 / 0.922 | 4,173 |
| 100,000 | PostgreSQL | socket | 0.140 / 0.338 / 0.578 | 5,711 |
| 1,000,000 | openCacheDB | in process | 0.089 / 0.232 / 0.569 | 8,270 |
| 1,000,000 | RocksDB | in process | 0.090 / 0.214 / 0.440 | 8,712 |
| 1,000,000 | DuckDB | in process | 3.981 / 5.407 / 6.324 | 242 |
| 1,000,000 | Valkey | socket | 0.131 / 0.309 / 0.610 | 6,129 |
| 1,000,000 | Valkey, 3 I/O threads | socket | 0.136 / 0.330 / 0.643 | 5,912 |
| 1,000,000 | Redis | socket | 0.148 / 0.375 / 0.643 | 5,224 |
| 1,000,000 | Redis, 3 I/O threads | socket | 0.167 / 0.424 / 0.676 | 4,812 |
| 1,000,000 | PostgreSQL | socket | 0.144 / 0.334 / 0.553 | 5,728 |

### Single upserts, 8 clients

| Rows | System | Where | ms p50 / p95 / p99 | Upserts/s |
|---:|---|---|---:|---:|
| 100,000 | openCacheDB | in process | 0.342 / 0.545 / 0.864 | 22,400 |
| 100,000 | RocksDB | in process | 0.297 / 0.627 / 1.089 | 23,476 |
| 100,000 | RocksDB, no fsync | in process | 0.025 / 0.052 / 0.075 | 273,931 |
| 100,000 | DuckDB | in process | 9.896 / 21.103 / 27.918 | 738 |
| 100,000 | Valkey | socket | 0.322 / 0.643 / 1.073 | 21,967 |
| 100,000 | Valkey, 3 I/O threads | socket | 0.444 / 0.766 / 1.466 | 16,629 |
| 100,000 | Valkey, 3 I/O threads, everysec | socket | 0.076 / 0.157 / 0.255 | 88,864 |
| 100,000 | Valkey, everysec | socket | 0.175 / 0.289 / 0.342 | 43,502 |
| 100,000 | Redis | socket | 0.297 / 0.578 / 0.889 | 23,839 |
| 100,000 | Redis, 3 I/O threads | socket | 0.210 / 0.485 / 0.971 | 32,132 |
| 100,000 | Redis, 3 I/O threads, everysec | socket | 0.106 / 0.232 / 0.346 | 65,764 |
| 100,000 | Redis, everysec | socket | 0.161 / 0.281 / 0.330 | 44,808 |
| 100,000 | PostgreSQL | socket | 0.362 / 0.709 / 1.450 | 19,136 |
| 100,000 | PostgreSQL, synchronous_commit off | socket | 0.102 / 0.301 / 0.518 | 61,192 |
| 1,000,000 | openCacheDB | in process | 0.354 / 0.578 / 1.036 | 21,456 |
| 1,000,000 | RocksDB | in process | 0.261 / 0.537 / 0.946 | 26,251 |
| 1,000,000 | RocksDB, no fsync | in process | 0.024 / 0.051 / 0.089 | 279,984 |
| 1,000,000 | DuckDB | in process | 9.896 / 21.103 / 27.394 | 744 |
| 1,000,000 | Valkey | socket | 0.317 / 0.619 / 1.073 | 22,016 |
| 1,000,000 | Valkey, 3 I/O threads | socket | 0.395 / 0.766 / 1.663 | 17,584 |
| 1,000,000 | Valkey, 3 I/O threads, everysec | socket | 0.073 / 0.140 / 0.232 | 92,395 |
| 1,000,000 | Valkey, everysec | socket | 0.173 / 0.289 / 0.338 | 43,705 |
| 1,000,000 | Redis | socket | 0.330 / 0.643 / 1.139 | 21,273 |
| 1,000,000 | Redis, 3 I/O threads | socket | 0.183 / 0.358 / 0.578 | 39,027 |
| 1,000,000 | Redis, 3 I/O threads, everysec | socket | 0.101 / 0.224 / 0.338 | 68,575 |
| 1,000,000 | Redis, everysec | socket | 0.179 / 0.301 / 0.346 | 41,060 |
| 1,000,000 | PostgreSQL | socket | 0.350 / 0.692 / 1.384 | 20,139 |
| 1,000,000 | PostgreSQL, synchronous_commit off | socket | 0.101 / 0.285 / 0.469 | 63,058 |

### Upserts of 100 rows per request, 1 client

| Rows | System | Where | ms p50 / p95 / p99 | Rows/s |
|---:|---|---|---:|---:|
| 100,000 | openCacheDB | in process | 0.241 / 0.477 / 0.791 | 272,136 |
| 100,000 | RocksDB | in process | 0.522 / 0.758 / 1.106 | 170,550 |
| 100,000 | DuckDB | in process | 10.551 / 13.566 / 15.139 | 9,114 |
| 100,000 | Valkey | socket | 0.371 / 0.684 / 1.036 | 221,900 |
| 100,000 | Valkey, 3 I/O threads | socket | 0.362 / 0.651 / 1.171 | 219,967 |
| 100,000 | Redis | socket | 0.322 / 0.586 / 0.856 | 250,675 |
| 100,000 | Redis, 3 I/O threads | socket | 0.528 / 0.897 / 1.171 | 162,292 |
| 100,000 | PostgreSQL | socket | 1.286 / 1.958 / 2.376 | 69,793 |
| 1,000,000 | openCacheDB | in process | 0.276 / 0.553 / 0.831 | 202,280 |
| 1,000,000 | RocksDB | in process | 0.473 / 0.709 / 1.036 | 189,562 |
| 1,000,000 | DuckDB | in process | 37.487 / 46.399 / 299.890 | 1,989 |
| 1,000,000 | Valkey | socket | 0.412 / 0.741 / 1.155 | 200,380 |
| 1,000,000 | Valkey, 3 I/O threads | socket | 0.428 / 0.758 / 1.171 | 193,040 |
| 1,000,000 | Redis | socket | 0.428 / 0.766 / 1.188 | 186,913 |
| 1,000,000 | Redis, 3 I/O threads | socket | 0.477 / 0.831 / 1.073 | 182,145 |
| 1,000,000 | PostgreSQL | socket | 1.548 / 2.277 / 2.834 | 58,638 |

### Upserts of 100 rows per request, 8 clients

| Rows | System | Where | ms p50 / p95 / p99 | Rows/s |
|---:|---|---|---:|---:|
| 100,000 | openCacheDB | in process | 0.684 / 1.401 / 3.424 | 811,943 |
| 100,000 | RocksDB | in process | 1.237 / 1.974 / 2.736 | 599,870 |
| 100,000 | RocksDB, no fsync | in process | 1.089 / 1.630 / 2.056 | 692,730 |
| 100,000 | DuckDB | in process | 29.753 / 49.545 / 68.682 | 26,142 |
| 100,000 | Valkey | socket | 1.204 / 1.892 / 2.769 | 606,536 |
| 100,000 | Valkey, 3 I/O threads | socket | 1.253 / 2.146 / 3.621 | 528,616 |
| 100,000 | Valkey, 3 I/O threads, everysec | socket | 0.594 / 0.750 / 1.089 | 1,198,990 |
| 100,000 | Valkey, everysec | socket | 0.643 / 1.057 / 1.450 | 1,062,066 |
| 100,000 | Redis | socket | 1.122 / 1.696 / 2.572 | 656,872 |
| 100,000 | Redis, 3 I/O threads | socket | 0.946 / 1.630 / 2.179 | 747,601 |
| 100,000 | Redis, 3 I/O threads, everysec | socket | 0.444 / 0.807 / 1.188 | 1,527,092 |
| 100,000 | Redis, everysec | socket | 0.485 / 0.791 / 1.073 | 1,424,680 |
| 100,000 | PostgreSQL | socket | 3.293 / 6.062 / 7.766 | 218,471 |
| 100,000 | PostgreSQL, synchronous_commit off | socket | 1.909 / 4.227 / 6.324 | 360,768 |
| 1,000,000 | openCacheDB | in process | 0.791 / 1.532 / 3.785 | 673,638 |
| 1,000,000 | RocksDB | in process | 1.286 / 1.974 / 2.867 | 581,259 |
| 1,000,000 | RocksDB, no fsync | in process | 1.270 / 1.909 / 2.376 | 591,736 |
| 1,000,000 | DuckDB | in process | 84.410 / 121.110 / 133.690 | 9,244 |
| 1,000,000 | Valkey | socket | 1.302 / 1.925 / 2.638 | 560,020 |
| 1,000,000 | Valkey, 3 I/O threads | socket | 1.499 / 2.277 / 3.359 | 493,180 |
| 1,000,000 | Valkey, 3 I/O threads, everysec | socket | 0.545 / 0.799 / 1.155 | 1,261,246 |
| 1,000,000 | Valkey, everysec | socket | 0.668 / 0.963 / 1.171 | 1,088,573 |
| 1,000,000 | Redis | socket | 1.221 / 1.892 / 2.638 | 590,225 |
| 1,000,000 | Redis, 3 I/O threads | socket | 1.012 / 1.843 / 2.605 | 673,896 |
| 1,000,000 | Redis, 3 I/O threads, everysec | socket | 0.489 / 0.831 / 1.171 | 1,388,095 |
| 1,000,000 | Redis, everysec | socket | 0.514 / 0.741 / 0.905 | 1,392,652 |
| 1,000,000 | PostgreSQL | socket | 3.850 / 6.783 / 8.585 | 195,965 |
| 1,000,000 | PostgreSQL, synchronous_commit off | socket | 2.605 / 5.407 / 8.454 | 271,735 |

### Visibility of a new package of 1,000 rows

| Rows | System | Where | sent to visible, ms p50 / p95 / p99 | confirmed to read, ms p50 / p99 |
|---:|---|---|---:|---:|
| 100,000 | openCacheDB | in process | 1.171 / 2.703 / 3.228 | 0.0013 / 0.0037 |
| 100,000 | RocksDB | in process | 1.073 / 1.352 / 1.597 | 0.0088 / 0.0293 |
| 100,000 | DuckDB | in process | 7.963 / 9.765 / 10.945 | 1.4008 / 2.3101 |
| 100,000 | Valkey | socket | 1.663 / 3.785 / 5.276 | 0.0535 / 0.2529 |
| 100,000 | Valkey, 3 I/O threads | socket | 1.663 / 4.014 / 9.765 | 0.0550 / 1.1878 |
| 100,000 | Redis | socket | 1.696 / 2.408 / 3.490 | 0.0535 / 0.3174 |
| 100,000 | Redis, 3 I/O threads | socket | 1.958 / 2.605 / 3.588 | 0.1080 / 1.0732 |
| 100,000 | PostgreSQL | socket | 5.734 / 7.373 / 9.634 | 0.1295 / 0.3543 |
| 1,000,000 | openCacheDB | in process | 1.122 / 1.597 / 3.490 | 0.0014 / 0.0034 |
| 1,000,000 | RocksDB | in process | 0.971 / 1.253 / 1.434 | 0.0083 / 0.0204 |
| 1,000,000 | DuckDB | in process | 8.159 / 9.372 / 26.608 | 1.4336 / 2.1791 |
| 1,000,000 | Valkey | socket | 1.597 / 2.146 / 2.441 | 0.0494 / 0.1935 |
| 1,000,000 | Valkey, 3 I/O threads | socket | 1.499 / 1.974 / 2.310 | 0.0499 / 0.2847 |
| 1,000,000 | Redis | socket | 1.597 / 3.064 / 4.489 | 0.0489 / 0.1587 |
| 1,000,000 | Redis, 3 I/O threads | socket | 1.991 / 3.260 / 4.882 | 0.0978 / 1.0199 |
| 1,000,000 | PostgreSQL | socket | 6.455 / 7.766 / 8.225 | 0.1234 / 0.2847 |

### Writing, 4 writers, packages of 1,000 rows

| Rows | System | Where | Rows/s, confirmed | Rows/s, in final files | Commit ms p50 / p95 / p99 | Peak memory MiB, client + server | of it source rows | Disk MB |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 100,000 | openCacheDB | in process | 1,816,332 | 971,534 | 1.96 / 3.10 / 3.52 | 65 | 52 | 1.4 |
| 100,000 | openCacheDB append path, no keys | in process | 3,620,172 | – | 0.86 / 2.20 / 6.18 | 34 | 22 | 0.5 |
| 100,000 | RocksDB | in process | 1,579,554 | 974,944 | 2.11 / 3.16 / 5.60 | 65 | 52 | 2.4 |
| 100,000 | DuckDB | in process | 424,466 | 323,740 | 8.98 / 13.57 / 16.32 | 121 | 53 | 7.6 |
| 100,000 | Valkey | socket | 951,022 | – | 3.69 / 7.31 / 7.57 | 54 + 10 | 52 | 4.2 |
| 100,000 | Valkey, 3 I/O threads | socket | 921,489 | – | 3.95 / 5.87 / 7.18 | 54 + 11 | 53 | 4.2 |
| 100,000 | Redis | socket | 965,437 | – | 3.95 / 5.28 / 5.60 | 54 + 11 | 52 | 4.2 |
| 100,000 | Redis, 3 I/O threads | socket | 934,842 | – | 3.88 / 5.73 / 6.26 | 54 + 12 | 53 | 4.2 |
| 100,000 | PostgreSQL | socket | 551,755 | – | 6.52 / 11.60 / 19.27 | 54 + 106 | 53 | 18.8 |
| 1,000,000 | openCacheDB | in process | 1,328,039 | 1,262,674 | 2.18 / 5.21 / 8.03 | 387 | 229 | 12.8 |
| 1,000,000 | openCacheDB append path, no keys | in process | 4,097,521 | – | 0.77 / 1.71 / 3.44 | 207 | 150 | 9.8 |
| 1,000,000 | RocksDB | in process | 1,964,559 | 1,177,551 | 1.89 / 2.77 / 3.49 | 307 | 229 | 22.8 |
| 1,000,000 | DuckDB | in process | 320,256 | 291,545 | 9.76 / 16.45 / 109.58 | 435 | 229 | 85.7 |
| 1,000,000 | Valkey | socket | 734,754 | – | 4.18 / 11.47 / 14.62 | 230 + 80 | 229 | 42.4 |
| 1,000,000 | Valkey, 3 I/O threads | socket | 769,408 | – | 3.75 / 11.47 / 31.85 | 230 + 83 | 229 | 42.4 |
| 1,000,000 | Redis | socket | 879,972 | – | 4.42 / 6.13 / 8.16 | 230 + 81 | 229 | 42.4 |
| 1,000,000 | Redis, 3 I/O threads | socket | 861,178 | – | 4.15 / 7.18 / 8.72 | 230 + 81 | 229 | 42.4 |
| 1,000,000 | PostgreSQL | socket | 597,372 | – | 6.06 / 10.55 / 14.22 | 230 + 282 | 229 | 188.5 |

### Memory while serving point reads, 1 client

| Rows | System | Where | MiB, client + server |
|---:|---|---|---:|
| 100,000 | openCacheDB | in process | 42 |
| 100,000 | RocksDB | in process | 36 |
| 100,000 | DuckDB | in process | 67 |
| 100,000 | Valkey | socket | 29 + 14 |
| 100,000 | Valkey, 3 I/O threads | socket | 30 + 15 |
| 100,000 | Redis | socket | 29 + 16 |
| 100,000 | Redis, 3 I/O threads | socket | 29 + 17 |
| 100,000 | PostgreSQL | socket | 30 + 104 |
| 1,000,000 | openCacheDB | in process | 130 |
| 1,000,000 | RocksDB | in process | 70 |
| 1,000,000 | DuckDB | in process | 86 |
| 1,000,000 | Valkey | socket | 29 + 80 |
| 1,000,000 | Valkey, 3 I/O threads | socket | 30 + 81 |
| 1,000,000 | Redis | socket | 30 + 84 |
| 1,000,000 | Redis, 3 I/O threads | socket | 30 + 85 |
| 1,000,000 | PostgreSQL | socket | 30 + 325 |

### SQL over one tenant (`top_cost`) after all updates

| Rows | System | Where | ms p50 / p95 / p99 |
|---:|---|---|---:|
| 100,000 | openCacheDB | in process | 31.4 / 77.3 / 91.3 |
| 100,000 | openCacheDB, compacted | in process | 3.4 / 5.6 / 7.9 |
| 100,000 | DuckDB | in process | 2.6 / 4.0 / 4.6 |
| 100,000 | PostgreSQL | socket | 2.8 / 42.2 / 45.9 |
| 1,000,000 | openCacheDB | in process | 58.2 / 144.4 / 170.0 |
| 1,000,000 | openCacheDB, compacted | in process | 4.9 / 5.8 / 6.5 |
| 1,000,000 | DuckDB | in process | 4.0 / 5.7 / 6.2 |
| 1,000,000 | PostgreSQL | socket | 20.6 / 41.7 / 51.6 |

### openCacheDB through its Python binding

| Rows | System | ms p50 / p95 / p99 | per second |
|---:|---|---:|---:|
| 100,000 | Point read, 1 client | 0.0010 / 0.0016 / 0.0024 | 360,028 |
| 1,000,000 | Point read, 1 client | 0.0013 / 0.0018 / 0.0025 | 283,352 |
| 100,000 | Point read, 8 clients | 0.0012 / 0.0018 / 0.0028 | 280,521 |
| 1,000,000 | Point read, 8 clients | 0.0014 / 0.0020 / 0.0032 | 256,539 |
| 100,000 | Single upsert, 8 clients | 0.391 / 0.638 / 1.136 | 18,838 |
| 1,000,000 | Single upsert, 8 clients | 0.375 / 0.608 / 0.954 | 19,816 |
| 100,000 | Package sent to visible | 1.541 / 1.908 / 2.443 | – |
| 1,000,000 | Package sent to visible | 1.567 / 2.005 / 2.671 | – |

### openCacheDB's index

| Rows | System | Accounted MiB | Bytes per row | Open, s |
|---:|---|---:|---:|---:|
| 100,000 | openCacheDB | 9 | 90 | 0.03 |
| 1,000,000 | openCacheDB | 86 | 90 | 0.36 |

"Of it source rows" is the memory of the generated rows, which every client holds before it starts. The index holds every live
row in memory. `max_index_bytes` (1 GiB by default) is a hard limit for the index, not for the whole process. See the
[crate's README](../../../cortex-rs/crates/opencachedb-hot/README.md).

## How each system is used

Settings and access paths were chosen in short trials beforehand, always for the faster one.

| System | Version, Rust client | Access |
|---|---|---|
| openCacheDB | 0.2, direct | defaults |
| RocksDB | 11.8.1, `rocksdb` 0.25.0 | HyperClockCache of 1 GiB, Bloom filters, hash index in blocks, LZ4, pipelined writes, recycled WAL files; `WriteBatch`, `batched_multi_get`; compacted before the reads |
| Valkey, Redis | 9.2.2, 8.12.2, `redis` 1.8.5 | AOF with `appendfsync always`, no snapshots, 1 and 3 I/O threads; AOF rewritten after loading |
| DuckDB | 2.0.1, `duckdb` 1.20001.0 (C API) | Arrow appender for packages, a staging table for batches, prepared statements; one thread per small request, which was faster |
| PostgreSQL | 16.16, `postgres` 0.19.15 | binary `COPY`, prepared statements, `unnest` for batches; `shared_buffers` 1 GB, `fillfactor` 85, `VACUUM (FREEZE, ANALYZE)` after loading |

- **`MGET` and `MSET` instead of a pipeline.** In the trial with Redis, a pipeline of single commands reached 51 to 73 % of their
  speed, because one command costs the server less than a hundred.
- **The same encoding** for openCacheDB, RocksDB, Valkey and Redis: a packed binary value, smaller than JSON or a hash.
- **Tenants.** The tenant is part of the key everywhere. PostgreSQL runs without row-level security, which would cost it time.

## Method

| | |
|---|---|
| Machine | cloud VM, 4 vCPU Xeon 2.10 GHz, 16 GB RAM, ext4 with `nobarrier` |
| Same rows | every system starts from the same typed rows in memory and returns typed rows; its own encoding is timed |
| Reads, upserts | random existing keys, each client has its own connection and waits for its answer; 2 s per cell after 0.4 s warm-up |
| Contention | readers pick any tenant; each writer keeps to its own tenant, so no two clients change the same row |
| Visibility | a second client asks for the last row of the next package until it is there, with a 20 µs pause; 150 packages |
| Writing | *confirmed*: all commits returned. *In final files*: also flushed from the log or checkpointed |
| Disk | after compaction, AOF rewrite or `VACUUM` where the system has it; openCacheDB uncompacted |
| Same answers | all six get the same updates and deletes; then point reads and SQL must give identical answers, or the run stops |
| Order | each run starts with another system |

Raw results: `results/2026-12-22-point.json.gz`. The commit recorded there is the parent of the measured code, which was
committed while the run was in progress.

**One change came after the run:** the store now checks the tenant's folder for links before every write. Old and new code,
measured alternately 5 times at 1,000,000 rows: single upserts with 1 client were 8 % slower, all other differences were
within the spread of the runs. The tables show the state before that change.

## Run it

Needs Rust, a C++ compiler, libclang, PostgreSQL 16, `valkey-server` and `redis-server`. A missing system stops the run.
Building RocksDB takes some minutes. The build downloads DuckDB's release library. Where that is blocked, unpack
`duckdb-shared-libs-linux-amd64.tar.gz` from DuckDB's GitHub release and set `DUCKDB_LIB_DIR` to its folder, as was done
here.

```bash
pip install duckdb pyarrow 'psycopg[binary]' ./cortex-rs/crates/opencachedb-py
```

```bash
python tools/opencachedb/bench/point.py
```

`--valkey` and `--redis` name other programs to start, `--report FILE` prints the tables of an earlier result.
