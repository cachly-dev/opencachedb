"""Benchmark for keyed rows: openCacheDB against RocksDB, Valkey, Redis, DuckDB and PostgreSQL. See POINT.md.

All six run under one compiled load generator (native/), each through its fastest native client. This file only starts the
systems, checks that they agree and prints the tables. Python is timed in two places, both of them openCacheDB's own: its
binding, listed apart, and its SQL reader, which exists only in Python.

Every number is measured in this run. No factors, no estimates: a system that is not installed stops the run.
"""

from __future__ import annotations

import argparse
import contextlib
import gzip
import json
import os
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

import common as v1  # Data and measuring tools of the first benchmark.
from report import q
from run import environment
from systems import REPO, local_postgres

from opencachedb.store import Store  # noqa: E402 - systems.py puts it on the path.

NATIVE = REPO / "tools/opencachedb/bench/native"
TOOL = NATIVE / "target/release/ocdb-native"
EMBEDDED = ("openCacheDB", "RocksDB", "DuckDB")
SERVERS = ("Valkey", "Redis", "PostgreSQL")
SYSTEMS = ("openCacheDB", "RocksDB", "DuckDB", "Valkey", "Redis", "PostgreSQL")
IO = ", 3 I/O threads"  # Faster for many clients, slower for one. Both are measured.
SETUPS = ("openCacheDB", "RocksDB", "DuckDB", "Valkey", "Valkey" + IO, "Redis", "Redis" + IO, "PostgreSQL")
RELAXED = {"RocksDB": "no fsync", "Valkey": "everysec", "Redis": "everysec", "PostgreSQL": "synchronous_commit off"}
KEYLESS = "openCacheDB append path, no keys"
BATCH, TENANTS = v1.BATCH, v1.TENANTS
CLIENTS = 8
MANY = 100  # Rows per request in readmany and updatemany, as in native/src/main.rs.
TOP_COST = ("SELECT query_hash, count(*), sum(cost_tokens) AS cost FROM records WHERE event = 'query' "
            "GROUP BY query_hash ORDER BY cost DESC, query_hash LIMIT 20")


def generate(path: Path, rows: int) -> None:
    v1.generate(path, rows)
    table = pq.read_table(path)
    ids = pa.array([f"r{i:08}" for i in range(rows)])
    pq.write_table(table.add_column(1, "record_id", ids), path)


def rust(*args: object, server: int | None = None) -> dict:
    # DuckDB's release library lies next to the program.
    libs = {str(p.parent) for p in NATIVE.glob("target/**/libduckdb.so")} | {os.environ.get("DUCKDB_LIB_DIR", "")}
    r = subprocess.run([str(a) for a in args], capture_output=True, text=True,
                       env={**os.environ, "LD_LIBRARY_PATH": ":".join(sorted(libs - {""})),
                            **({"OCDB_SERVER_PID": str(server)} if server else {})})
    if r.returncode:
        raise RuntimeError(f"{args[1:]} failed:\n{r.stderr}")
    return json.loads(r.stdout or "{}")


def quantiles(ms: list[float], prefix: str = "") -> dict:
    return {f"{prefix}p{p}": q(ms, p) for p in (50, 95, 99)}


# --------------------------------------------- the parts of openCacheDB in Python


def event(nr: int) -> dict:
    return {"ts_ms": v1.START + nr, "event": "query", "query_hash": f"{nr % 500:08x}", "hit": False, "latency_us": 900,
            "cost_tokens": nr % 1000, "lesson_row_id": None, "injected_tokens": None, "prevented_tokens": None,
            "prevented_error": None}


def binding(store: Store, what: str, clients: int, seconds: float, rows: int) -> dict:
    """The same closed loop as in native/, through the Python binding."""
    gate, out = threading.Barrier(clients), [[] for _ in range(clients)]
    span: list[tuple[float, float]] = []

    def work(w: int) -> None:
        rng, clock, n = random.Random(w), time.perf_counter, 0

        def once() -> tuple[float, float]:
            nonlocal n
            n += 1
            t = rng.randrange(TENANTS) if what == "read" else w
            block = rng.randrange(rows // (BATCH * TENANTS)) * TENANTS + t
            tenant, key = v1.tenant(t), f"r{block * BATCH + rng.randrange(BATCH):08}"
            if what == "read":
                t0 = clock()
                found = store.get(tenant, key)
                t1 = clock()
                assert found is not None
            else:
                e = event(n)
                t0 = clock()
                store.put(tenant, key, e)
                t1 = clock()
            return t0, t1

        end = clock() + seconds / 5
        while clock() < end:
            once()
        gate.wait()
        start = clock()
        while True:
            t0, t1 = once()
            out[w].append((t1 - t0) * 1e3)
            if t1 - start > seconds:
                span.append((start, t1))
                return

    v1.run_threads(clients, work)
    ms = [v for o in out for v in o]
    return {"seconds": max(s[1] for s in span) - min(s[0] for s in span), "ops": len(ms), **quantiles(ms)}


def visibility(store: Store, packages: int) -> dict:
    """A second thread asks for the last row of the next package, with a 20 us pause that lets the writer run."""
    sent, acked, tenant = [], [], v1.tenant(0)
    for p in range(packages):
        rows = [(f"p{p:04}-{i:04}", event(i)) for i in range(BATCH)]
        last, seen, polling = rows[-1][0], [], threading.Event()

        def poll() -> None:
            while store.get(tenant, last) is None:
                polling.set()
                time.sleep(2e-5)
            seen.append(time.perf_counter())

        t = threading.Thread(target=poll, daemon=True)
        t.start()
        if not polling.wait(10):
            raise RuntimeError("the package is there before it was sent")
        t0 = time.perf_counter()
        store.put_many(tenant, rows)
        t1 = time.perf_counter()
        assert store.get(tenant, last) is not None
        acked.append((time.perf_counter() - t1) * 1e3)
        t.join()
        sent.append((seen[0] - t0) * 1e3)
    return {"seconds": 0, "ops": packages, **quantiles(sent), **quantiles(acked, "ack_")}


def child(cfg: dict) -> dict:
    """One phase in a process of its own, so that memory does not mix."""
    phase = cfg["phase"]
    with Store(cfg["root"]) as store:
        if phase == "answers":
            found = []
            for w in range(TENANTS):
                with store.scope(v1.tenant(w)) as s:
                    found.append([[h, n, int(c)] for h, n, c in s.query(TOP_COST).rows])
            return {"sql": found}
        if phase == "sql":
            ms = []
            for w in range(CLIENTS):
                if cfg["compact"]:
                    store.compact(v1.tenant(w))
                with store.scope(v1.tenant(w)) as s:
                    s.query(TOP_COST)
                    for _ in range(cfg["samples"] // CLIENTS):
                        t0 = time.perf_counter()
                        assert len(s.query(TOP_COST).rows) == 20
                        ms.append((time.perf_counter() - t0) * 1e3)
            r = {"seconds": 0, "ops": len(ms), **quantiles(ms)}
        elif phase == "visible":
            r = visibility(store, cfg["packages"])
        else:
            r = binding(store, phase, cfg["clients"], cfg["seconds"], cfg["rows"])
    return {**r, "rss_end_kib": v1.kib("VmRSS"), "rss_peak_kib": v1.kib("VmHWM")}


def python(cfg: dict) -> dict:
    r = subprocess.run([sys.executable, __file__, "--child", json.dumps(cfg)], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"{cfg['phase']} in Python failed:\n{r.stderr}")
    return json.loads(r.stdout)


# ------------------------------------------------------------ orchestration


@contextlib.contextmanager
def resp_server(exe: str, folder: Path, io_threads: int):
    folder.mkdir()
    sock = folder / "s"
    log = (folder / "log").open("w")
    p = subprocess.Popen([exe, "--port", "0", "--unixsocket", sock, "--dir", folder, "--save", "", "--appendonly", "yes",
                          "--appendfsync", "always", "--auto-aof-rewrite-percentage", "0", "--io-threads",
                          str(io_threads)], stdout=log, stderr=log)
    try:
        for _ in range(200):
            if sock.exists():
                break
            if p.poll() is not None:
                raise RuntimeError((folder / "log").read_text())
            time.sleep(0.05)
        yield str(sock), p.pid
    finally:
        p.terminate()
        p.wait()
        log.close()


@contextlib.contextmanager
def started(setup: str, work: Path, args: argparse.Namespace, pg: dict):
    """Yields what the native client connects to, the server's process id and a function for the bytes on disk."""
    system, folder = setup.split(",")[0], work / "data"
    folder.mkdir()
    try:
        if system == "PostgreSQL":
            import psycopg
            with psycopg.connect(pg["dsn"], autocommit=True) as con:
                con.execute("DROP TABLE IF EXISTS records")
                yield pg["dsn"], pg["server"], lambda: con.execute(
                    "SELECT pg_total_relation_size('records')").fetchone()[0]
        elif system in SERVERS:
            with resp_server(getattr(args, system.lower()), folder / "srv", 3 if IO in setup else 1) as (sock, pid):
                yield sock, pid, lambda: size(folder)
        else:
            yield str(folder / "db"), None, lambda: size(folder)
    finally:
        shutil.rmtree(folder)


def size(folder: Path) -> int:
    return sum(f.stat().st_size for f in folder.rglob("*") if f.is_file())


def bench(args: argparse.Namespace, work: Path, pg: dict) -> list[dict]:
    out: list[dict] = []
    for rows in args.rows:
        source = work / f"source-{rows}.parquet"
        generate(source, rows)
        for run in range(args.runs):
            shift = run * len(SETUPS) // args.runs
            order = SETUPS[shift:] + SETUPS[:shift]  # Nobody is always first.
            points, sqls = {}, {}
            for setup in order:
                system = setup.split(",")[0]
                with started(setup, work, args, pg) as (target, pid, disk):

                    def add(phase: str, result: dict, label: str = setup, client: str = "Rust", **kw) -> None:
                        print(f"{time.strftime('%H:%M:%S')} {rows:>8} rows, run {run + 1}: {label} {client} {phase} {kw}",
                              file=sys.stderr, flush=True)
                        out.append({"rows": rows, "run": run, "system": label, "phase": phase, "client": client, **kw,
                                    **result})

                    def native(phase: str, *a: object, strict: bool = True) -> dict:
                        with v1.Meter(work, pid) as m:
                            r = rust(TOOL, system, target, "fest" if strict else "locker", phase, *a)
                        return {**r, "server_pss_peak_kib": m.peak}

                    if system == "openCacheDB":
                        r = rust(REPO / "cortex-rs/target/release/examples/ocdb-load", target, source, BATCH, 4, "rows")
                        ms = r.pop("latency_ms")
                        files = sum(f.stat().st_size for f in Path(target).rglob("*.parquet"))
                        add("load", {**r, **quantiles(ms), "disk_bytes": files}, KEYLESS)
                        shutil.rmtree(target)
                    r = native("load", source, BATCH, 4)
                    native("settle")
                    add("load", {**r, "disk_bytes": disk()})
                    found = native("agree", rows)
                    points[setup], sqls[setup] = found["points"], found["sql"]
                    if system == "openCacheDB":
                        sqls[system] = python({"phase": "answers", "root": target})["sql"]
                    for phase in ("read", "readmany"):
                        for clients in (1, CLIENTS):
                            add(phase, native(phase, rows, clients, args.seconds), clients=clients)
                    for phase in ("update", "updatemany"):
                        for clients in (1, CLIENTS):
                            add(phase, native(phase, rows, clients, args.seconds), clients=clients)
                        if system in RELAXED:
                            add(phase, native(phase, rows, CLIENTS, args.seconds, strict=False),
                                f"{setup}, {RELAXED[system]}", clients=CLIENTS)
                    add("visible", native("visible", args.packages))
                    if system in ("DuckDB", "PostgreSQL"):
                        add("sql", native("sql", args.samples))
                    if system == "openCacheDB":
                        base = {"root": target, "rows": rows, "seconds": args.seconds}
                        for phase, clients in (("read", 1), ("read", CLIENTS), ("update", CLIENTS)):
                            add(phase, python({**base, "phase": phase, "clients": clients}), client="Python",
                                clients=clients)
                        # Under names of its own ("p"), so the packages of the native client are not in the way.
                        add("visible", python({**base, "phase": "visible", "packages": args.packages}), client="Python")
                        for compact in (False, True):
                            add("sql", python({**base, "phase": "sql", "samples": args.samples, "compact": compact}),
                                system + ", compacted" * compact, "Python")
            if len(set(points.values())) != 1:
                raise RuntimeError(f"the systems disagree about single rows: {points}")
            if any(s != sqls["openCacheDB"] for s in sqls.values() if s):
                raise RuntimeError(f"the systems disagree about SQL: {[s for s in sqls if sqls[s] != sqls['openCacheDB']]}")
        source.unlink()
    return out


# ------------------------------------------------------------------ tables


def markdown(doc: dict) -> str:
    data, out = doc["results"], []

    def place(label: str) -> tuple[int, bool, str]:
        name = label.split(",")[0].removesuffix(" append path")
        return SYSTEMS.index(name), label != name, label

    def groups(phase: str, client: str = "Rust", **kw) -> list[tuple[int, str, list[dict]]]:
        g: dict[tuple, list[dict]] = {}
        for r in data:
            if r["phase"] == phase and r["client"] == client and all(r.get(k) == v for k, v in kw.items()):
                g.setdefault((r["rows"], r["system"]), []).append(r)
        return [(*k, g[k]) for k in sorted(g, key=lambda k: (k[0], place(k[1])))]

    def med(runs: list[dict], f) -> float:
        return statistics.median(map(f, runs))

    def lat(runs: list[dict], digits: int = 3, prefix: str = "") -> str:
        return " / ".join(f"{med(runs, lambda r: r[f'{prefix}p{p}']):.{digits}f}" for p in (50, 95, 99)
                          if f"{prefix}p{p}" in runs[0])

    def rate(runs: list[dict], per: int = 1) -> str:
        return f"{med(runs, lambda r: r['ops'] * per / r['seconds']):,.0f}"

    def kind(label: str) -> str:
        return "in process" if place(label)[0] < len(EMBEDDED) else "socket"

    def table(title: str, head: list[str], rows: list[list[str]], where: bool = True) -> None:
        first = ["Rows", "System"] + ["Where"] * where
        out.extend([f"### {title}", "", "| " + " | ".join(first + head) + " |",
                    "|---:|---|" + "---|" * where + "---:|" * len(head), *("| " + " | ".join(r) + " |" for r in rows), ""])

    def row(r: int, s: str, *cells: str) -> list[str]:
        return [f"{r:,}", s, kind(s), *cells]

    def memory(g: list[dict], field: str) -> str:
        server = med(g, lambda x: x.get("server_pss_peak_kib") or 0) / 1024
        return f"{med(g, lambda x: x[field]) / 1024:,.0f}" + (f" + {server:,.0f}" if server else "")

    for phase, title, unit, per in (
            ("read", "Point reads", "Reads/s", 1), ("readmany", f"Reads of {MANY} keys per request", "Rows/s", MANY),
            ("update", "Single upserts", "Upserts/s", 1),
            ("updatemany", f"Upserts of {MANY} rows per request", "Rows/s", MANY)):
        for n in (1, CLIENTS):
            table(f"{title}, {n} client{'s' * (n > 1)}", ["ms p50 / p95 / p99", unit],
                  [row(r, s, lat(g, 4 if phase == "read" else 3), rate(g, per)) for r, s, g in groups(phase, clients=n)])
    table(f"Visibility of a new package of {BATCH:,} rows",
          ["sent to visible, ms p50 / p95 / p99", "confirmed to read, ms p50 / p99"],
          [row(r, s, lat(g), lat(g, 4, "ack_")) for r, s, g in groups("visible")])
    table(f"Writing, 4 writers, packages of {BATCH:,} rows",
          ["Rows/s, confirmed", "Rows/s, in final files", "Commit ms p50 / p95 / p99", "Peak memory MiB, client + server",
           "of it source rows", "Disk MB"],
          [row(r, s, f"{med(g, lambda x: r / x['seconds']):,.0f}",
               f"{med(g, lambda x: r / x['flushed_seconds']):,.0f}" if "flushed_seconds" in g[0] else "–", lat(g, 2),
               memory(g, "rss_peak_kib"), f"{med(g, lambda x: x['rss_before_kib']) / 1024:,.0f}",
               f"{med(g, lambda x: x['disk_bytes']) / 1e6:,.1f}") for r, s, g in groups("load")])
    table("Memory while serving point reads, 1 client", ["MiB, client + server"],
          [row(r, s, memory(g, "rss_end_kib")) for r, s, g in groups("read", clients=1)])
    sql = sorted(groups("sql") + groups("sql", "Python"), key=lambda g: (g[0], place(g[1])))
    table("SQL over one tenant (`top_cost`) after all updates", ["ms p50 / p95 / p99"],
          [row(r, s, lat(g, 1)) for r, s, g in sql])
    table("openCacheDB through its Python binding", ["ms p50 / p95 / p99", "per second"],
          [[f"{r:,}", name, lat(g, 4 if phase == "read" else 3), rate(g) if g[0]["seconds"] else "–"]
           for phase, name, kw in (("read", "Point read, 1 client", {"clients": 1}),
                                   ("read", "Point read, 8 clients", {"clients": CLIENTS}),
                                   ("update", "Single upsert, 8 clients", {"clients": CLIENTS}),
                                   ("visible", "Package sent to visible", {}))
           for r, _, g in groups(phase, "Python", **kw)], where=False)
    table("openCacheDB's index", ["Accounted MiB", "Bytes per row", "Open, s"],
          [[f"{r:,}", s, f"{med(g, lambda x: x['index_bytes']) / 2**20:,.0f}",
            f"{med(g, lambda x: x['index_bytes'] / x['entries']):.0f}", f"{med(g, lambda x: x['open_seconds']):.2f}"]
           for r, s, g in groups("read", clients=1) if s == "openCacheDB"], where=False)
    return "\n".join(out).rstrip() + "\n"


def locked_version(crate: str) -> str:
    lines = (NATIVE / "Cargo.lock").read_text().splitlines()
    return lines[lines.index(f'name = "{crate}"') + 1].split('"')[1]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rows", type=int, nargs="+", default=[100_000, 1_000_000])
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--seconds", type=float, default=2, help="per read and update cell, after a fifth of it as warm-up")
    p.add_argument("--packages", type=int, default=150, help="samples for visibility")
    p.add_argument("--samples", type=int, default=80, help="SQL queries per cell")
    p.add_argument("--valkey", default="valkey-server", help="program to start")
    p.add_argument("--redis", default="redis-server", help="program to start")
    p.add_argument("--work-dir", type=Path, help="parent of the temporary data folder; decides which disk is measured")
    p.add_argument("--out", type=Path, default=Path("point-results.json.gz"))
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
    subprocess.run(["cargo", "build", "--release", "--locked"], cwd=NATIVE, check=True)
    with tempfile.TemporaryDirectory(prefix="ocdb-point-", dir=args.work_dir) as tmp:
        work = Path(tmp)
        work.chmod(0o755)  # The postgres user must reach its own folder below.
        with local_postgres(work) as pg:
            env = environment({**pg, "work": str(work)}, ["Valkey", "Redis"])
            env["clients"] = {c: locked_version(c) for c in ("rocksdb", "librocksdb-sys", "duckdb", "redis", "postgres")}
            for name in ("valkey", "redis"):
                env[name] = subprocess.run([getattr(args, name), "--version"], capture_output=True, text=True,
                                           check=True).stdout.strip()
            env["mount"] = subprocess.run(["findmnt", "-no", "FSTYPE,OPTIONS", "-T", work], capture_output=True,
                                          text=True).stdout.strip()
            doc = {"environment": env, "settings": {k: v for k, v in vars(args).items() if isinstance(v, (int, float, list))},
                   "results": bench(args, work, pg)}
    slim = json.loads(json.dumps(doc), parse_float=lambda f: float(f"{float(f):.5g}"))
    args.out.write_bytes(gzip.compress(json.dumps(slim).encode(), mtime=0))
    print(markdown(doc), end="")


if __name__ == "__main__":
    main()
