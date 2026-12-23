# Build and reproduce

From the repository root:

```bash
cd cortex-rs && cargo check --workspace --all-targets      # opencachedb-ingest, -hot, -x100 and the crates they use
cd tools/opencachedb-nano && cargo test --release           # no_std core, C ABI, WebAssembly wrapper
```

Benchmarks:

* ClickBench, YCSB and point-lookup runs: `tools/opencachedb/bench/` (`README.md`, `CLICKBENCH_YCSB.md`). The native load generator in `tools/opencachedb/bench/native` builds against the crates in `cortex-rs/crates`.
* Experiments: `bench/experimental-ocdb-100x` and `bench/experimental-fusion-100x`, each with a `REPORT.md` that lists the exact commands and results.

License: Apache-2.0, see [LICENSE](LICENSE).
