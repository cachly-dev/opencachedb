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
