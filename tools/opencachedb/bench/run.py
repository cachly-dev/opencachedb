"""Benchmark: openCacheDB, Valkey, Redis, DuckDB and PostgreSQL. See README.md for method and results.

Every number is measured in this run. No factors, no estimates: a system that does not run is missing.
"""

from __future__ import annotations

import argparse
import contextlib
import gzip
import hashlib
import json
import os
import platform
import random
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import duckdb
import limits
import pyarrow as pa
from common import (BATCH, DAY, DAYS, MIXED_RATE, QUERIES, READERS, SETS, TENANTS, Meter, generate, kib, param,
                    run_readers, run_threads, tenant)
from report import markdown
from systems import CLASSES, IMAGES, REPO, SYSTEMS, TenantScope, local_postgres, redis_server


def answers(system, rows: int) -> str:
    """Digest of fixed queries for every tenant. All systems must agree before any time counts."""
    h = hashlib.sha256()
    for i in range(TENANTS):
        run, rng = system.reader(tenant(i)), random.Random(i)
        for name in (n for n in QUERIES if n != "ping"):
            for _ in range(3):
                found = [[None if v is None else v if isinstance(v, str) else int(v) for v in r]
                         for r in run(name, param(name, rng, i, rows))]
                assert found or name == "last_20", f"{name} is empty for {tenant(i)}"
                h.update(repr(found).encode())
    return h.hexdigest()


def updates(system, rows: int, clients: int, seconds: float) -> dict:
    """Every client changes one value in one random row per commit."""
    done, lat = [], []
    fns = [system.updater(tenant(i)) for i in range(clients)]
    start = time.perf_counter()

    def work(i: int) -> None:
        rng = random.Random(i)
        while time.perf_counter() - start < seconds:
            ts, t0 = param("point", rng, i, rows), time.perf_counter()
            fns[i](ts, rng.randrange(9000))
            lat.append((time.perf_counter() - t0) * 1e3)
        done.append(i)

    run_threads(clients, work)
    return {"seconds": time.perf_counter() - start, "latency_ms": lat}


def freshness(root: Path, source: Path, system) -> dict:
    """How long a reader needs to take in a batch that another process has just confirmed."""
    done = threading.Event()

    def write() -> None:
        try:
            system.ingest(source, 2, MIXED_RATE)
        finally:
            done.set()

    thread, new, idle = threading.Thread(target=write), [], []
    with TenantScope(root, tenant(0), threads=1) as s:
        thread.start()
        while not done.is_set():
            before, t0 = s._now.seen, time.perf_counter()
            s.refresh()
            (idle if s._now.seen == before else new).append((time.perf_counter() - t0) * 1e3)
            time.sleep(0.0005)
    thread.join()
    return {"new_ms": new, "idle_ms": random.Random(0).sample(idle, min(len(idle), 2000))}


def child(cfg: dict) -> dict:
    """One phase in a process of its own, so that memory peaks do not mix."""
    system = CLASSES[cfg["system"]](cfg)
    phase, source, rows, work = cfg["phase"], Path(cfg["source"]), cfg["rows"], Path(cfg["work"])

    def meter() -> Meter:
        return Meter(work, system.server)

    if phase == "ingest":
        if hasattr(system, "reset"):
            system.reset()
        os.sync()
        with meter() as total:
            with meter() as m:
                result = system.ingest(source, cfg["writers"])
            t0 = time.perf_counter()
            if hasattr(system, "settle"):
                system.settle()
            settle = time.perf_counter() - t0
            os.sync()
        if cfg["system"] == "openCacheDB":  # The loader measures itself; reading the source must not count.
            rss = result["rss_peak_kib"]
            return {**total.out, **result, "rss_peak_kib": rss, "disk_bytes": system.disk_bytes()}
        # `result` comes last: its client time leaves out the preparation of the source.
        return {**m.out, **result, "settled_seconds": result["seconds"] + settle, "device_bytes": total.out["device_bytes"],
                "server_pss_peak_kib": total.out["server_pss_peak_kib"], "disk_bytes": system.disk_bytes(),
                "settle_server_cpu_seconds": total.out["server_cpu_seconds"] - m.out["server_cpu_seconds"],
                "settle_client_cpu_seconds": total.out["client_cpu_seconds"] - m.out["client_cpu_seconds"]}
    if phase == "sort":
        system.sort_from(source)
        return {"disk_bytes": system.disk_bytes()}
    if phase == "answers":
        return {"digest": answers(system, rows)}
    if phase == "open":
        times = []
        for i in range(100):
            t0 = time.perf_counter()
            TenantScope(system.root, tenant(i % TENANTS), threads=1).close()
            times.append((time.perf_counter() - t0) * 1e3)
        return {"latency_ms": times}
    if phase == "fresh":
        return freshness(system.root, source, system)
    if phase == "updates":
        with meter() as m:
            result = updates(system, rows, cfg["readers"], cfg["cap"])
        return {**m.out, **result}
    if phase == "join":
        system.dimensions()
        times, end = [], time.perf_counter() + cfg["cap"]
        with meter() as m:
            while len(times) < 30 and (not times or time.perf_counter() < end):
                t0 = time.perf_counter()
                digest = hashlib.sha256(repr([[int(v) if not isinstance(v, str) else v for v in r]
                                              for r in system.join()]).encode()).hexdigest()
                times.append((time.perf_counter() - t0) * 1e3)
        return {**m.out, "latency_ms": times, "digest": digest}
    if phase == "read":
        with meter() as m:
            result = run_readers(system.reader, list(SETS[cfg["queries"]]), cfg["readers"], rows, cfg["seed"],
                                 per_query=cfg["per_query"], cap=cfg["cap"])
        return {**m.out, **result}
    assert phase == "mixed"
    done, write = threading.Event(), {}
    together = threading.Barrier(2)  # Readers and writers have connected and warmed up; now both begin.

    def writer() -> None:
        try:
            write.update(system.ingest(source, 2, MIXED_RATE, together.wait))
        finally:
            together.abort()
            done.set()

    thread = threading.Thread(target=writer)
    thread.start()
    try:
        with meter() as m:
            result = run_readers(system.reader, [n for n in QUERIES if n != "ping"], READERS, rows, cfg["seed"],
                                 cap=cfg["cap"], until=done, ready=together.wait)
            thread.join()
    finally:
        together.abort()  # If the readers fail, the writer must not wait for them.
    if not write:
        raise RuntimeError("the writer failed")
    return {**m.out, **result, "write": write}


# ------------------------------------------------------------ orchestration


def spawn(cfg: dict) -> dict:
    r = subprocess.run([sys.executable, __file__, "--child", json.dumps(cfg)], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"{cfg['system']} {cfg['phase']} failed:\n{r.stderr}")
    return json.loads(r.stdout)


def wipe(work: Path) -> None:
    shutil.rmtree(work / "ocdb", ignore_errors=True)
    for f in work.glob("*.duckdb*"):
        f.unlink()


def raw_size(source: Path) -> dict:
    """Bytes of the same rows as CSV, and how few would do.

    The lower bound is the entropy of each column on its own, given event and hit. Timestamps and tenants cost
    nothing there, because they follow from the position. A compressor that finds relations between columns can
    go below it.
    """
    with duckdb.connect() as con:
        con.execute(f"CREATE VIEW s AS SELECT * FROM '{source}'")
        rows = con.execute("SELECT count(*) FROM s").fetchone()[0]
        csv = con.execute("SELECT sum(length(concat_ws(',', tenant_id, ts_ms, event, coalesce(query_hash, ''), "
                          "coalesce(hit::VARCHAR, ''), coalesce(latency_us::VARCHAR, ''), "
                          "coalesce(cost_tokens::VARCHAR, ''), coalesce(lesson_row_id::VARCHAR, ''), "
                          "coalesce(injected_tokens::VARCHAR, ''), '', '')) + 1) FROM s").fetchone()[0]
        kinds = con.execute("SELECT sum(-n / t * log2(n / t)) FROM (SELECT count(*) AS n, sum(count(*)) OVER () AS t "
                            "FROM s GROUP BY event, hit)").fetchone()[0]
        parts = " + ".join(f"coalesce(entropy({c}), 0)" for c in
                           ("query_hash", "latency_us", "cost_tokens", "lesson_row_id", "injected_tokens"))
        inside = con.execute(f"SELECT sum(n * bits) / sum(n) FROM (SELECT count(*) AS n, {parts} AS bits FROM s "
                             "GROUP BY event, hit)").fetchone()[0]
    return {"csv_bytes": int(csv), "entropy_bytes_per_row": (kinds + inside) / 8, "raw_rows": rows}


@contextlib.contextmanager
def server(system: str, work: Path, pg: dict):
    if system in IMAGES:
        with redis_server(system, work) as cfg:
            yield cfg
    else:
        yield pg if system == "PostgreSQL" else {}


def bench(args: argparse.Namespace, work: Path, pg: dict, out: list[dict], save) -> None:
    systems = [s for s in SYSTEMS if s not in args.skip]
    for rows in args.rows:
        source, extra = work / f"source-{rows}.parquet", work / f"extra-{rows}.parquet"
        generate(source, rows)
        # New rows start after the 30 days, so they add work without changing the older windows.
        generate(extra, args.mixed_seconds * MIXED_RATE * BATCH, DAYS * DAY)
        for run in range(args.runs):
            wipe(work)
            order = systems[run % len(systems):] + systems[:run % len(systems)]  # Nobody is always first.
            digests, joins = {}, {}
            for system in order:
                with server(system, work, pg) as where:
                    base = {"system": system, "work": str(work), "source": str(source), "seed": run, "rows": rows,
                            "cap": args.cap, **where}

                    def record(phase: str, label: str = system, **cfg) -> dict:
                        print(f"{time.strftime('%H:%M:%S')} {rows:>8} rows, run {run + 1}: {label} {phase} {cfg}",
                              file=sys.stderr, flush=True)
                        r = spawn({**base, "phase": phase, **cfg})
                        keep = {k: v for k, v in cfg.items() if k in ("writers", "readers", "queries")}
                        out.append({"rows": rows, "run": run, "system": label, "phase": phase, **keep, **r})
                        return r

                    def clean() -> None:
                        if system == "openCacheDB":
                            shutil.rmtree(work / "ocdb", ignore_errors=True)
                        if system == "DuckDB":
                            (work / "bench.duckdb").unlink(missing_ok=True)

                    if rows <= args.single_writer_up_to:
                        record("ingest", writers=1)
                    if system == "openCacheDB":
                        clean()
                        record("ingest", "openCacheDB, columns", writers=4, mode="columns")
                    if system in IMAGES:
                        record("ingest", f"{system}, everysec", writers=4, mode="everysec")
                    clean()
                    record("ingest", writers=4)
                    digests[system] = spawn({**base, "phase": "answers"})["digest"]
                    if system == "DuckDB":
                        record("sort", "DuckDB, sorted", mode="sorted")
                    variant = {"DuckDB": ("DuckDB, sorted", "sorted"), "openCacheDB": ("openCacheDB, cached", "cached")}
                    for label, mode in [(system, "")] + ([variant[system]] if system in variant else []):
                        for readers in (1, READERS):
                            for queries in ("analytics", "point"):
                                record("read", label, readers=readers, queries=queries, mode=mode,
                                       per_query=args.per_query * (1 if queries == "analytics" else 10))
                    record("read", readers=READERS, queries="ping", per_query=args.per_query * 10)
                    if system == "openCacheDB":
                        record("open")
                    record("mixed", source=str(extra), cap=2 * args.mixed_seconds)
                    if system == "openCacheDB":  # Second, so it also reads the rows that the run above has added.
                        record("mixed", "openCacheDB, cached", source=str(extra), cap=2 * args.mixed_seconds, mode="cached")
                    if system == "openCacheDB":
                        record("fresh", source=str(extra))
                    if hasattr(CLASSES[system], "updater"):
                        for clients in (1, READERS):
                            record("updates", readers=clients, cap=3)
                    if hasattr(CLASSES[system], "join"):
                        joins[system] = record("join", cap=5)["digest"]
                save()
            if len(set(digests.values())) != 1 or len(set(joins.values())) > 1:
                raise RuntimeError(f"the systems disagree about the answers: {digests} {joins}")


def environment(pg: dict, skip: list[str]) -> dict:
    cpu = next((line.split(":")[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")), platform.machine())
    commit = subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    env = {"cpu": cpu, "cores": os.cpu_count(), "ram_mib": kib("MemTotal", "", "meminfo") // 1024,
           "kernel": platform.release(), "python": platform.python_version(), "duckdb": duckdb.__version__,
           "pyarrow": pa.__version__, "commit": commit}
    for name, (image, binary) in IMAGES.items():
        if name not in skip:
            env[name.lower()] = subprocess.run(["docker", "run", "--rm", "--entrypoint", binary, image, "--version"],
                                               check=True, capture_output=True, text=True).stdout.strip()
    if pg:
        with CLASSES["PostgreSQL"](pg).connect() as con:
            env["postgresql"] = con.execute("SHOW server_version").fetchone()[0]
            env["postgresql_settings"] = {k: con.execute(f"SHOW {k}").fetchone()[0] for k in
                                          ("fsync", "synchronous_commit", "shared_buffers", "max_wal_size")}
    return env


def in_order(x):
    """Every list of numbers sorted."""
    if isinstance(x, dict):
        return {k: in_order(v) for k, v in x.items()}
    if isinstance(x, list):
        return sorted(x) if x and all(isinstance(v, (int, float)) for v in x) else [in_order(v) for v in x]
    return x


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rows", type=int, nargs="+", default=[10_000, 100_000, 500_000, 2_000_000, 5_000_000])
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--per-query", type=int, default=400, help="samples per query and run (default: 400)")
    p.add_argument("--cap", type=float, default=8, help="most seconds per read cell (default: 8)")
    p.add_argument("--mixed-seconds", type=int, default=10)
    p.add_argument("--single-writer-up-to", type=int, default=500_000, help="skip one writer above this many rows")
    p.add_argument("--skip", nargs="*", default=[], choices=SYSTEMS[1:])
    p.add_argument("--pg-dsn", help="use this server instead of a throwaway local one; needs a superuser, "
                                    "and DROPS the schema ocdb_bench")
    p.add_argument("--work-dir", type=Path, help="parent of the temporary data folder; decides which disk is measured")
    p.add_argument("--out", type=Path, default=Path("results.json.gz"))
    p.add_argument("--report", type=Path, help="only print the tables of an earlier results file")
    p.add_argument("--child", help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.child:
        print(json.dumps(child(json.loads(args.child))))
        return
    if args.report:
        print(markdown(json.loads(gzip.decompress(args.report.read_bytes()))), end="")
        return
    if any(r % (BATCH * TENANTS) for r in args.rows):
        p.error(f"--rows must be multiples of {BATCH * TENANTS}")
    subprocess.run(["cargo", "build", "--release", "--locked", "-p", "opencachedb-ingest", "--example", "ocdb-load"],
                   cwd=REPO / "cortex-rs", check=True)
    with tempfile.TemporaryDirectory(prefix="ocdb-bench-", dir=args.work_dir) as tmp, contextlib.ExitStack() as stack:
        work = Path(tmp)
        work.chmod(0o755)  # The postgres user must reach its own folder below.
        hardware = limits.probe(work)
        pg = {}
        if "PostgreSQL" not in args.skip:
            pg = {"dsn": args.pg_dsn, "server": None} if args.pg_dsn else stack.enter_context(local_postgres(work))
        generate(work / "sample.parquet", 500_000)
        doc = {"environment": environment(pg, args.skip), "hardware": hardware,
               "data": raw_size(work / "sample.parquet"),
               "settings": {"batch_rows": BATCH, "tenants": TENANTS, "runs": args.runs, "per_query": args.per_query,
                            "cap_seconds": args.cap, "mixed_seconds": args.mixed_seconds,
                            "mixed_batches_per_second": MIXED_RATE,
                            "postgresql_location": "given by --pg-dsn" if args.pg_dsn else "local throwaway cluster"},
               "results": []}

        def save() -> None:
            # Three digits are finer than the noise. Sorted samples compress far better, and no table needs their
            # order. mtime=0: the same results give the same file.
            slim = in_order(json.loads(json.dumps(doc), parse_float=lambda f: float(f"{float(f):.3g}")))
            args.out.write_bytes(gzip.compress(json.dumps(slim, separators=(",", ":")).encode(), mtime=0))

        bench(args, work, pg, doc["results"], save)
        save()
    print(markdown(doc), end="")


if __name__ == "__main__":
    main()
