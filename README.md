# openCacheDB

**Four places to fail. One place to start.**

Every new event in a modern AI or data stack usually means four separate systems to operate, synchronize, monitor, and recover: a fast cache (Redis), durable storage (RocksDB), analytics (DuckDB), and similarity search (Vector Cache).

**openCacheDB** unifies all four workloads into one compact, memory-safe, crash-tested engine — scaling from a **152 KB SRAM microcontroller** to **6.67 million reads/second** on standard cloud servers.

**[Live Benchmarks & Architecture (opencachedb.dev)](https://opencachedb.dev)** · **[CPU Reranker (Ben)](https://openben.dev)** · **[AI Team Memory (Cachly)](https://cachly.dev)**

---

## Verified Benchmarks

### 1. Throughput & Storage Footprint (Native 6-DB Benchmark)

| Workload | Competitor Baseline | **openCacheDB** | Advantage |
| :--- | :--- | :---: | :---: |
| **YCSB-C Point Reads** | RocksDB: 1.65M reads/s | **6.67M reads/s** | **4.0× faster** |
| **5M ClickBench Disk Size** | DuckDB: 179 MB | **87 MB** | **2.1× smaller** |
| **Crash Recovery (Forced SIGKILL)** | Manual WAL/replica repair | **400 / 400 forced kills, 0 lost batches** | **100% durable** |
| **Edge / MCU Footprint (Nano)** | — | **152 KB SRAM · 335,801 reads/s** (ESP32-C6) | **0.2 Watt** |

### 2. v0.5 — Parallel WAL Lanes

| Metric | **openCacheDB v0.5** |
| :--- | :---: |
| **4 concurrent writers** | **+88 %** |
| **YCSB-A** | **155,620 ops/s** |

### 3. openCacheDB 100×

| Metric | **openCacheDB 100×** | Gain |
| :--- | :---: | :---: |
| **YCSB-A** | **2.38 M ops/s** | **25×** |
| **Writes** | **10.6 M/s** | **5.4×** |
| **Crash tests** | **42 crashes, 0 data loss** | **100% durable** |

### 4. Storage-Native Fusion

- **0.85 ms p50** on 100k texts
- **0 heap allocations**

### 5. GPU Vector Search — RTX 4080 SUPER vs. Xeon E5-2697 v4 (26–27 Dec 2026)

Vector-search results from the research build, measured against one **NVIDIA RTX 4080 SUPER** and an **Intel Xeon E5-2697 v4 from 2016 (22 threads, AVX2, no AVX-512)**. The throughput and storage comparison against other databases is in sections 1 to 4.

**Stage 1 — 1-bit search, 1,000,000 vectors (p50 per question):**

| Setting | CPU | GPU | Result |
| :--- | ---: | ---: | :--- |
| **1,000 tenants** | **10.7 µs** | 34.5 µs | **CPU 3.2× faster** |
| 1 tenant, 22 CPU cores | 1,754 µs | **266.6 µs** | GPU 6.6× faster (760× faster than a CPU f32 scan at 202.8 ms) |
| 1 tenant, 1 CPU core | 6,536 µs | **266.6 µs** | GPU 24.5× faster |
| 10,000,000 vectors, 1 tenant, 22 CPU cores | 13,375 µs | **1,204 µs** | GPU 11.1× faster |

- **Columnar analytics, 6 queries:** GPU **2.434 ms** vs. openCacheDB on CPU 40.887 ms (**16.8×**), DuckDB 2.0.1 on CPU 99.082 ms and cuDF 88.198 ms. openCacheDB, DuckDB and cuDF give the same answers.
- **GPU answers equal the Rust answers:** 0 deviations in 100 rounds (69,600 questions).
- **Memory per vector:** 60.8 bytes at 1 bit (1/25.3 of f32), 111.2 bytes at 2 bit (1/13.8 of f32).
- **Hybrid router:** within 1.03× to 1.04× of the better path. Overhead 86 to 616 ns per call.
- **Hardware note:** The GPU wins above were measured against a CPU **without AVX-512**.

**Stage 4 — 3 full passes, 1,000 tenants, Recall@10 level 0.99 (`nq` queries, fastest pass per cell):**

| Arm | Recall@10 | 1 query p50 | 512 at once | Energy / query |
| :--- | ---: | ---: | ---: | ---: |
| openCacheDB 1-bit + f32 re-rank, CPU | 0.9960 | **31.3 µs** | 236,790 /s | – |
| openCacheDB 1-bit + f32 re-rank, GPU | 0.9960 | 41.0 µs | **1,063,061 /s** | **0.165 mJ** |
| FAISS GPU Flat (best FAISS arm) | 1.0000 | 94.1 µs | 9,006 /s | 5.674 mJ |
| FAISS GPU IVF-Flat | 1.0000 | 153.8 µs | 6,474 /s | 8.125 mJ |
| RAPIDS cuVS CAGRA | 0.9997 | 758.0 µs | 1,572 /s | 27.665 mJ |

- **GPU 1-bit vs. CAGRA:** 18.5× lower latency, 676× higher throughput, 168× less energy per query.
- **GPU 1-bit vs. best FAISS arm:** 2.3× lower latency, 118× higher throughput, 34× less energy per query.
- **1 tenant (`nq`):** GPU 96.9 µs vs. CAGRA 830.2 µs and FAISS IVF-Flat 969.6 µs. With 512 questions at once the GPU is 11.0× the CPU.
- **Answer check:** 0 deviating answers in 16 of 16 settings.
- **Undecided:** One question at 1,000 tenants and Recall@10 0.99 (CPU 31.3 µs, GPU 41.0 µs incl. launch, 32.8 µs compute only). Only 1 of 3 passes put the CPU ahead.

Method, all tables and limits: **[memory-wall-benchmark / Stage 4](https://github.com/cachly-dev/memory-wall-benchmark/blob/main/STAGE4_CPU_VS_GPU_2026_12_27.md)**.

### 6. Columnar Analytics (79 ms vs. DuckDB 307 ms)

Verified across 10 ClickBench queries on 5M real rows (4 CPU cores, identical answers verified against DuckDB 2.0.1):

| Metric (10 ClickBench Queries, 5M Rows) | **openCacheDB Analytics** | **DuckDB 2.0.1** | Advantage |
| :--- | :---: | :---: | :--- |
| **Warm (1 GiB cache)** | **79 ms** | 307 ms | **3.89× faster** |
| **Default cache (64 MiB)** | **212 ms** | 5,626 ms (baseline) | **26.5× faster** |
| **Pure Arithmetic (8 queries)** | **13.7 ms** | 39.6 ms | **2.89× faster (0 slower)** |
| **CPU Time / Peak RAM** | **0.29 s · 353 MiB** | 1.18 s · 465 MiB | **4.07× less CPU · 24 % less RAM** |

### 7. Per-Tenant Relational SQL & 5-Database Ingest Comparison

Per-tenant relational SQL (`JOINs`, `GROUP BY`, window functions, immediate read-after-write) unified inside the same Rust engine:

| Workload | **openCacheDB** | Competitor Baselines | Advantage |
| :--- | :---: | :--- | :--- |
| **100-Row Write + Read @ 5M Rows** | **0.34 ms** | DuckDB 3.3 ms · DataFusion 18 ms · SQLite 55 ms | **9.7× to 162× faster** |
| **Simple SQL Aggregates (5M Rows)** | **5.5×–5.7× vs DuckDB** | DuckDB 2.0.1 | **5.5×–5.7× faster** |
| **5M-Row Ingest Throughput (5-DB Suite)** | **5.23M rows/s** (`0.52 ms` commit p50) | Valkey 0.26M · Redis 0.28M · Postgres 0.65M · DuckDB 0.78M | **6.7× to 20× faster** |
| **5M-Row Disk / Peak RAM** | **22.6 MB Disk · 299 MiB RAM** | Postgres 810 MB · Redis/Valkey 513 MB / 1,244 MiB · DuckDB 95 MB | **35.8× smaller than Postgres** |

---

## Architecture: Four Systems -> One Engine

```text
The familiar stack (4 systems to sync & monitor):
  Incoming Event -> [Redis] + [RocksDB] + [DuckDB] + [Vector Cache]

With openCacheDB (1 compact engine):
  Incoming Event -> [ openCacheDB: Cache · Durable Log · Analytics · Vectors ]
```

- **Zero Sync Drift:** One write feeds hot cache, durable WAL, columnar analytics, and vector search simultaneously.
- **Enterprise & GDPR Ready:** Per-tenant encryption, cryptographic `erase_tenant` across all tiers, and signed audit logs.
- **Runs Everywhere:** Identical core semantics from embedded ESP32-C6 microcontrollers (`no_std`, zero heap) to Raspberry Pi 5 to dedicated EU cloud servers.

---

## Ecosystem

- **[opencachedb.dev](https://opencachedb.dev)** — Interactive benchmarks, architecture diagrams & Managed EU plans
- **[openben.dev](https://openben.dev)** — GPU-free CPU reranker with live online adaptation
- **[cachly.dev](https://cachly.dev)** — Shared AI team memory for coding agents
