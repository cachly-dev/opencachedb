"""Data, queries and measuring tools shared by all systems."""

from __future__ import annotations

import contextlib
import os
import random
import resource
import threading
import time
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

TENANTS = 10
BATCH = 1000
DAY = 86_400_000
START = 1_760_000_000_000 // DAY * DAY  # The data covers 30 days from here.
DAYS = 30
HASHES = 500
READERS = 8
MIXED_RATE = 20  # Batches per second while reading.

COLUMNS = {"tenant_id": "VARCHAR", "ts_ms": "BIGINT", "event": "VARCHAR", "query_hash": "VARCHAR", "hit": "BOOLEAN",
           "latency_us": "UBIGINT", "cost_tokens": "UBIGINT", "lesson_row_id": "UBIGINT",
           "injected_tokens": "UBIGINT", "prevented_tokens": "UBIGINT", "prevented_error": "BOOLEAN"}

# One text for all SQL systems; {t} is the tenant filter where the system does not add it itself. Redis and Valkey
# have no query language; systems.py holds the same queries as Lua.
ANALYTICS = {
    "window": "SELECT count(*), count(*) FILTER (WHERE hit), sum(cost_tokens) FROM usage_events "
              "WHERE {t} ts_ms >= {p} AND ts_ms < {p} + 86400000",
    "top_cost": "SELECT query_hash, count(*), sum(cost_tokens) AS cost FROM usage_events "
                "WHERE {t} ts_ms >= {p} - 2592000000 AND event = 'query' "
                "GROUP BY query_hash ORDER BY cost DESC, query_hash LIMIT 20",
    "daily_p95": "SELECT ts_ms - ts_ms % 86400000 AS day, count(*), "
                 "percentile_disc(0.95) WITHIN GROUP (ORDER BY latency_us) FROM usage_events "
                 "WHERE {t} ts_ms >= {p} - 2592000000 GROUP BY 1 ORDER BY 1",
    "last_20": "SELECT ts_ms, hit, latency_us FROM usage_events WHERE {t} query_hash = {p} "
               "ORDER BY ts_ms DESC LIMIT 20",
}
POINT = {"point": "SELECT ts_ms, event, query_hash, latency_us, cost_tokens FROM usage_events WHERE {t} ts_ms = {p}"}
PING = {"ping": "SELECT 1"}  # What client, driver and transport cost without any work.
QUERIES = {**ANALYTICS, **POINT, **PING}
SETS = {"analytics": ANALYTICS, "point": POINT, "ping": PING}


def tenant(i: int) -> str:
    return f"tenant-{i}"


def step(rows: int) -> int:
    return max(1, DAYS * DAY // rows)


def param(name: str, rng: random.Random, who: int, rows: int) -> int | str:
    if name == "last_20":
        return f"{rng.randrange(HASHES):08x}"
    if name == "point":  # Always a row that exists.
        batch = rng.randrange(rows // BATCH // TENANTS) * TENANTS + who
        return START + (batch * BATCH + rng.randrange(BATCH)) * step(rows)
    return START + rng.randrange(DAYS) * DAY + rng.randrange(DAY)


def generate(path: Path, rows: int, offset_ms: int = 0) -> None:
    """Batches of BATCH rows, one tenant each, tenants in turn. hash() makes it the same every time."""
    with duckdb.connect() as con:
        con.execute("SET threads = 1")
        con.execute(f"""COPY (
            WITH r AS (SELECT i, hash(i) AS h, hash(i, 1) % 1000000 / 1e6 AS u, i % 10 = 9 AS recall FROM range({rows}) t(i))
            SELECT 'tenant-' || (i // {BATCH} % {TENANTS}) AS tenant_id,
                ({START + offset_ms} + i * {step(rows)})::BIGINT AS ts_ms,
                CASE WHEN recall THEN 'recall' ELSE 'query' END AS event,
                CASE WHEN NOT recall THEN printf('%08x', floor(u * u * u * {HASHES})::BIGINT) END AS query_hash,
                CASE WHEN NOT recall THEN h % 5 <> 0 END AS hit,
                CASE WHEN NOT recall THEN (200 + h % 9000)::UBIGINT END AS latency_us,
                CASE WHEN NOT recall THEN (CASE WHEN h % 5 = 0 THEN 100 + h % 1900 ELSE 0 END)::UBIGINT END AS cost_tokens,
                CASE WHEN recall THEN (h % 5000)::UBIGINT END AS lesson_row_id,
                CASE WHEN recall THEN (80 + h % 320)::UBIGINT END AS injected_tokens,
                NULL::UBIGINT AS prevented_tokens, NULL::BOOLEAN AS prevented_error
            FROM r ORDER BY i) TO '{path}' (FORMAT parquet)""")


def source_batches(source: Path) -> list[pa.Table]:
    whole = pq.read_table(source).combine_chunks()
    return [whole.slice(i, BATCH) for i in range(0, whole.num_rows, BATCH)]


# --------------------------------------------------------------- measuring


def kib(field: str, pid: int | str = "self", file: str = "status") -> int:
    try:
        for line in Path(f"/proc/{pid}/{file}").read_text().splitlines():
            if line.startswith(field + ":"):
                return int(line.split()[1])
    except OSError:  # The process has just ended.
        pass
    return 0


def disk_written(path: Path) -> int:
    """Bytes the block device below `path` has written since boot, by anyone."""
    dev = path.stat().st_dev
    try:
        return int(Path(f"/sys/dev/block/{os.major(dev)}:{os.minor(dev)}/stat").read_text().split()[6]) * 512
    except OSError:  # Not a plain block device.
        return 0


class Meter:
    """CPU seconds of client and server, peak server memory and bytes written, from enter to exit.

    Server memory is the summed PSS of all server processes: RSS would count shared buffers once per process.
    """

    def __init__(self, work: Path, server: int | None) -> None:
        self.work, self.pid, self.peak = work, server, 0
        self._stop, self._thread = threading.Event(), threading.Thread(target=self._run)
        self.out: dict = {}

    def _server(self) -> list[str]:
        children = Path(f"/proc/{self.pid}/task/{self.pid}/children").read_text().split()
        return [str(self.pid), *children]

    def _memory(self) -> int:
        return sum(kib("Pss", p, "smaps_rollup") for p in self._server())

    def _server_cpu(self) -> float:
        """Live processes plus those that have ended (counted by their parent)."""
        ticks = 0
        for p in self._server() if self.pid else []:
            with contextlib.suppress(OSError):
                f = Path(f"/proc/{p}/stat").read_text().rsplit(")", 1)[1].split()
                ticks += int(f[11]) + int(f[12]) + (int(f[13]) + int(f[14]) if p == str(self.pid) else 0)
        return ticks / os.sysconf("SC_CLK_TCK")

    @staticmethod
    def client_cpu() -> float:
        return sum(r.ru_utime + r.ru_stime for r in map(resource.getrusage,
                                                         (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)))

    def _run(self) -> None:
        while not self._stop.wait(0.1):
            self.peak = max(self.peak, self._memory())

    def __enter__(self) -> Meter:
        if self.pid:
            self.peak = self._memory()
            self._thread.start()
        self._before = self.client_cpu(), self._server_cpu(), disk_written(self.work)
        return self

    def __exit__(self, *_: object) -> None:
        client, server = self.client_cpu() - self._before[0], self._server_cpu() - self._before[1]
        if self.pid:
            self._stop.set()
            self._thread.join()
        self.out = {"client_cpu_seconds": client, "server_cpu_seconds": server, "server_pss_peak_kib": self.peak,
                    "rss_peak_kib": kib("VmHWM"), "device_bytes": disk_written(self.work) - self._before[2]}


def run_threads(n: int, work) -> None:
    """Run work(0..n-1) in threads and raise the first error."""
    errors: list[BaseException] = []

    def guard(i: int) -> None:
        try:
            work(i)
        except BaseException as e:  # noqa: BLE001 - raised below
            errors.append(e)

    threads = [threading.Thread(target=guard, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]


def run_writers(batches: list, writers: int, commit, rate: float | None = None, ready=lambda: None) -> dict:
    """`commit(worker, batch)` returns once the batch is durable. Same rules as examples/ocdb-load.rs.

    `ready` is called once connections and data are prepared, and may wait. With a rate, writers give up after twice
    the planned time: a system that cannot keep up would take hours.
    """
    ready()
    before, latencies = kib("VmRSS"), []
    todo, lock = iter(enumerate(batches)), threading.Lock()
    start, cpu = time.perf_counter(), Meter.client_cpu()
    give_up = start + 2 * len(batches) / rate if rate else float("inf")

    def work(w: int) -> None:
        while True:
            with lock:
                nr, batch = next(todo, (None, None))
            if nr is None or time.perf_counter() > give_up:
                return
            t0 = time.perf_counter()
            if rate:
                due = start + nr / rate
                time.sleep(max(0.0, due - t0))
                t0 = due
            commit(w, batch)
            latencies.append((time.perf_counter() - t0) * 1e3)

    run_threads(writers, work)
    return {"seconds": time.perf_counter() - start, "latency_ms": latencies, "rss_before_kib": before,
            "client_cpu_seconds": Meter.client_cpu() - cpu}


def run_readers(make_query, names: list[str], readers: int, rows: int, seed: int, *, per_query: int = 0,
                cap: float = 0, until: threading.Event | None = None, ready=lambda: None) -> dict:
    """Reader i works for tenant i and sends the queries in turn; closed loop. Ends after `per_query` samples or
    `cap` seconds, whichever comes first; with `until`, when that is set or after `cap` seconds."""
    latencies: dict[str, list[float]] = {q: [] for q in names}
    fns = [make_query(tenant(i)) for i in range(readers)]
    begin: list[float] = []

    gate = threading.Barrier(readers, action=lambda: (ready(), begin.append(time.perf_counter())))

    def work(i: int) -> None:
        rng = random.Random(seed * 1000 + i)
        try:
            warm = time.perf_counter() + cap
            for _ in range(3):  # Warm up: each query once, then again if there is time.
                for name in names:
                    fns[i](name, param(name, rng, i, rows))
                if time.perf_counter() > warm:
                    break
            gate.wait()
            n = 0
            while (not until.is_set() if until else n < per_query // readers) and time.perf_counter() - begin[0] < cap:
                n += 1
                for name in names:
                    p = param(name, rng, i, rows)
                    t0 = time.perf_counter()
                    fns[i](name, p)
                    latencies[name].append((time.perf_counter() - t0) * 1e3)
        except BaseException:
            gate.abort()
            raise

    run_threads(readers, work)
    return {"seconds": time.perf_counter() - begin[0], "latency_ms": latencies}
