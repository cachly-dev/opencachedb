# Experiment: openCacheDB with one thread per core

Code: [`cortex-rs/crates/opencachedb-x100`](../../cortex-rs/crates/opencachedb-x100), behind the Cargo feature
`experimental-ocdb-100x`, Linux only. Baseline: `opencachedb-hot` and `opencachedb-ingest` at `4bd48e7` (`main`).
Measured on 2026-12-23.

## Verdict

**Target met on durable writes, not on multi-core scaling.** The target was one of the two, with no confirmed write lost.

| Target | Result | Met |
|---|---|---|
| ≥ 2 × durable WAL write throughput | **5.4 ×** at 16,000 rows in flight, against main's fastest mode found. **26 ×** at 256 single-row writes in flight | yes |
| ≥ 2 × YCSB-A/C multi-core scaling, as throughput on 4 cores | YCSB-A **25 ×** at 256 in flight. YCSB-C **2.3 ×**, but only at 1,024 in flight | depends on load |
| ≥ 2 × multi-core scaling, as speed-up from 1 to 4 cores | YCSB-C 3.0 × (main: 4.3 ×). YCSB-A with 64 in flight gets *slower* with more cores, as main does | **no** |
| No confirmed write lost | 42 crashes, 1,839,581 confirmed changes, 0 lost | yes |

It is **not 100 ×** in any workload. And it is slower than main in one common case: **few concurrent readers**.

## Where it is slower or no better

- **Reads with 8 in flight: 2.7 × slower** (2.65 against 7.18 million ops/s). Three of four keys belong to another core, and
  the round trip costs about 3 µs, while main reads any key from any thread in 0.6 µs. At 64 in flight it is still slightly slower.
- **On a disk that really flushes, 8 updates in flight are no faster** (30,230 against 30,060 ops/s) and cost 3.6 × the CPU.
- **Every core spins all the time**, even when idle. Main sleeps.
- **SQPOLL is useless when every core has a shard**: 13,000 ops/s, less than main. Its kernel threads compete with the shards for
  the same cores. It would need spare cores.

## Capability check

| | |
|---|---|
| `io_uring_setup` | allowed. The abort gate (`EPERM`/`ENOSYS`) did not apply |
| with `SQPOLL` | allowed |
| registered buffers and files, `RWF_DSYNC`, `O_DIRECT` | work on ext4 |
| Fallback `pwritev2` with `O_DIRECT` | built, tested and measured as `direct`: 6.7 × main in YCSB-A at 256 in flight |

`cargo run --release --example ocdb-x100-bench --features experimental-ocdb-100x -- probe` prints the first two on any machine.

## Results

4 cores, 1 million rows, median of 5 runs of 5 s. *In flight* is the number of requests waiting for an answer at the same
time. Main needs one blocked thread for each; the experiment holds them in its 4 threads.

### YCSB, ops/s

| | In flight | main | experiment | Factor |
|---|---:|---:|---:|---:|
| **A**, 50 % updates | 8 | 49,761 | 99,445 | 2.0 |
| | 64 | 82,615 | 629,545 | 7.6 |
| | 256 | 94,164 | 2,377,900 | 25 |
| **C**, reads only | 8 | 7,177,630 | 2,654,789 | **0.37** |
| | 64 | 6,806,828 | 6,247,581 | **0.92** |
| | 1,024 | 7,177,630 (its best, 8 threads) | 16,185,393 | 2.3 |
| C, each core asks only for its own keys | 4 | 7,118,179 | 12,479,463 | 1.8 |

The last row is an upper bound for clients that know the partitioning. It is the only mode without any shared atomic.

| YCSB-A latency, µs | p50 | p99 | p99.9 |
|---|---:|---:|---:|
| main, 64 in flight | 22 | 3,956 | 5,887 |
| experiment, 64 in flight | 90 | 659 | 1,916 |
| main, 256 in flight | 89 | 13,882 | 19,821 |
| experiment, 256 in flight | 92 | 709 | 2,169 |

Reads and updates are mixed here. Main's median is a read from memory. Single outliers up to 114 ms occurred in the experiment.

### Durable writes only, rows/s

| In flight | main | Mode of main | experiment | Factor |
|---:|---:|---|---:|---:|
| 256 | 45,634 | single rows | 1,194,849 | 26 |
| 1,600 | 996,887 | packages of 100 | 5,449,665 | 5.5 |
| 4,000 | 1,469,136 | packages of 1,000 | 8,406,816 | 5.7 |
| 16,000 | 1,957,138 | packages of 1,000 | 10,607,115 | 5.4 |

The last three rows are medians of 3 runs. **Packages are not the same promise:** in main a package is stored entirely or not at all,
in the experiment each row stands alone. Main also writes packages of 1,000 as Parquet, which SQL can read; the experiment writes
no Parquet. `opencachedb-ingest`, which only appends, was not measured here.

### One to four cores, ops/s

| | 1 core | 2 cores | 4 cores | 1 → 4 |
|---|---:|---:|---:|---:|
| C, main | 1,513,440 | 3,160,090 | 6,566,674 | 4.3 |
| C, experiment, 1,024 in flight | 5,273,980 | 9,409,386 | 15,763,164 | 3.0 |
| A, main, 64 in flight | 131,673 | 116,464 | 86,805 | 0.7 |
| A, experiment, 64 in flight | 910,538 | 833,008 | 601,803 | 0.7 |

Median of 3 runs. In YCSB-A the number of requests is fixed, so four logs share what one log would write in one frame: more,
emptier frames for the same disk. More cores help writes only with more requests.

### On a file system with write barriers

The root disk is mounted `nobarrier`, so no system waits for a real flush there. This is the same test on ext4 with barriers,
on a loop device. Median of 3 runs. No checkpoint fell into these runs.

| YCSB-A, in flight | main | experiment | Factor |
|---:|---:|---:|---:|
| 8 | 30,060 | 30,230 | 1.0 |
| 64 | 79,678 | 201,264 | 2.5 |
| 256 | 85,937 | 780,165 | 9.1 |

### Filter and sum on packed columns

5 million rows of one tenant, warm, one thread, median of 5 runs. All variants must return the same rows and sums.

| ms | main, `Ingestor::scan` + sum | Packed, scalar | Packed, AVX2 | Packed, AVX-512 | Factor |
|---|---:|---:|---:|---:|---:|
| sum, no filter | 4.47 | 6.97 | 1.52 | 0.91 | 4.9 |
| time range, 10 % of rows | 0.235 | 0.606 | 0.124 | 0.087 | 2.7 |
| cost ≥ 900, 9 % of rows | 56.4 | 8.65 | 2.59 | 1.57 | 36 |
| 50 % of time and cost ≥ 500 | 71.9 | 4.67 | 1.22 | 0.84 | 85 |

**The two large factors are not a SIMD effect alone.** `Ingestor::scan` returns whole rows and copies every column of the hits; the
experiment returns only a count and a sum. Even its scalar version is 6.5 to 15 times faster there. The three packed columns take 4.93 bytes
per row. They are a snapshot: building it takes 0.57 s on 4 threads, and later changes are not in it.

## Crash safety

| Test | Rounds | Confirmed changes | Lost | Invented |
|---|---:|---:|---:|---:|
| `kill -9` (io_uring, `O_DIRECT`, SQPOLL) | 18 | 854,585 | 0 | 0 |
| Power loss, ext4 shut down while writing (same three) | 24 | 984,996 | 0 | 0 |
| Model: reordered and torn writes, 512-byte sectors | 600 | – | 0 | 0 |

The power loss uses `EXT4_IOC_SHUTDOWN` without a journal flush, on a file system of its own. Everything only in memory is gone
afterwards. A control in the same test proves that: an unsynced file is empty, a synced one intact. **Not covered:** a drive
that loses its own write cache or lies about a flush, and pulling a real plug.

## Iterations

YCSB, 4 cores. Iterations 0 and 1: median of 3 runs of 3 s; final: the tables above. A restart lies in between, so the final column
may come from another host.

| | 0: prototype | 1 | 2: final |
|---|---:|---:|---:|
| C, 64 in flight | 3,210,776 | 6,394,607 | 6,247,581 |
| C, 1,024 in flight | 9,489,183 | 17,220,351 | 16,185,393 |
| A, 64 in flight | 455,447 | 483,223 | 629,545 |
| A, 256 in flight | 1,287,955 | 1,845,221 | 2,377,900 |
| A, 256 in flight, p99.9 in ms | 13.3 | 6.8 | 2.2 |

**0 → 1. A hidden lock.** The profile (`samply`) showed 22 % of read time in glibc's allocator locks. Message buffers were allocated on
one core and grown or freed on another, which takes the lock of the foreign arena: a mutex between cores in a design that
promised none. Buffers now circulate and are never freed. Lookups also run in groups of 16 with prefetching.

**1 → 2. The tail.** Two causes, and the first guess was the smaller one:

1. A checkpoint copied all rows at once and stopped its shard for 18 ms. It now copies 64 KiB at a time between requests.
   **p99.9 did not improve from this alone.**
2. A trace of slow writes showed them exactly while new log segments were filled with zeros, 32 MiB in one burst. That blocked the disk for all
   shards for up to 30 ms. Segments are now reused, and new ones are filled in small direct writes.

Queue depth 1 per shard also beat 2 and 4: fewer, fuller frames.

## Bugs found on the way

- **Lost confirmed writes, SQPOLL only.** The registered file was swapped at a segment change while an earlier write could still be
  unread in the queue. The kernel looks the file up when it takes the entry, so the frame went into the *new* segment. The stress test
  failed 32 of 40 runs before the fix and 0 of 40 after. The shard now waits for its writes before swapping.
- `SINGLE_ISSUER` binds a ring to a thread, but a shard moves from the loading thread into the mesh. The flag is gone.
- A finished checkpoint was only noticed at the next segment change.

## Before any use in production

Missing: a blocking API for ordinary threads, atomic packages, Parquet output (SQL, export, backup), erasing a tenant without leftovers in the
log, sleeping when idle, and changing the number of shards. CI does not build the feature, so these tests do not run there.

If only one thing is taken over, the log is the best candidate: preallocated, reused segments with direct writes, and frames that name what
was already confirmed. Whether main gains from it without the thread-per-core part was not measured.

## Method

| | |
|---|---|
| Machine | cloud VM, 4 vCPU Xeon 2.1 GHz (AVX-512), 16 GB, Linux 6.18, ext4 with `nobarrier` |
| Binding | both sides run on CPUs 0 to cores − 1 |
| Workload | the Zipf generator, keys and row of `tools/opencachedb/bench`, with the same row encoding on both sides. Not an official YCSB result |
| Durability | main: `fdatasync`; experiment: `RWF_DSYNC` for each frame. An answer comes only after that |
| Main's settings | default. A log of 16 or 64 MiB instead of 4 did not make it faster (`iteration-0.jsonl`) |
| Order | a new store for each run; each round starts with another configuration |
| Noise | shared machine. Main's YCSB-A median with 64 in flight ranged from 82,615 to 99,240 between series |

Raw data: [`results/`](results).

```bash
cd cortex-rs && cargo build --release -p opencachedb-x100 --example ocdb-x100-bench --features experimental-ocdb-100x
cd ../bench/experimental-ocdb-100x
python3 run.py --out results/new.jsonl "hot - a 4 256" "mesh uring a 4 256"
```
