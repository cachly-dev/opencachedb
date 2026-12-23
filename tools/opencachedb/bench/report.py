"""Tables for README.md from a results file."""

from __future__ import annotations

import statistics
from collections.abc import Callable

from common import ANALYTICS, BATCH, DAYS, READERS, TENANTS

ORDER = ("openCacheDB", "Valkey", "Redis", "DuckDB", "PostgreSQL")
EMBEDDED = ("openCacheDB", "DuckDB")


def q(values: list[float], p: int) -> float:
    s = sorted(values)
    return s[min(len(s) - 1, -(-len(s) * p // 100) - 1)]  # Nearest rank.


def num(v: float) -> str:
    return f"{v:,.0f}" if v >= 100 else f"{v:.1f}" if v >= 1 else f"{v:.2f}"


def three(values: list[float]) -> str:
    return " / ".join(num(q(values, p)) for p in (50, 95, 99))


def table(head: list[str], rows: list[list[str]], left: int) -> list[str]:
    """`left`: index of the column with the system name."""
    return ["| " + " | ".join(head) + " |", "|" + "".join("---|" if i == left else "---:|" for i in range(len(head))),
            *("| " + " | ".join(r) + " |" for r in rows), ""]


def markdown(doc: dict) -> str:
    data, hw, raw = doc["results"], doc["hardware"], doc["data"]
    sizes = sorted({r["rows"] for r in data})
    csv_per_row = raw["csv_bytes"] / raw["raw_rows"]

    def pick(rows: int, phase: str, **kw) -> list[tuple[str, list[dict]]]:
        groups: dict[str, list[dict]] = {}
        for r in data:
            if r["rows"] == rows and r["phase"] == phase and all(r.get(k) == v for k, v in kw.items()):
                groups.setdefault(r["system"], []).append(r)
        return sorted(groups.items(), key=lambda g: (ORDER.index(g[0].split(",")[0]), g[0]))

    def med(runs: list[dict], f: Callable[[dict], float]) -> float:
        return statistics.median(map(f, runs))

    def latencies(runs: list[dict], name: str | None = None) -> list[float]:
        return [v for r in runs for v in (r["latency_ms"][name] if name else r["latency_ms"])]

    def rate(runs: list[dict]) -> float:
        return med(runs, lambda r: sum(map(len, r["latency_ms"].values())) / r["seconds"])

    def engine_mib(runs: list[dict]) -> float:
        """What writing added to the client, plus the server."""
        return med(runs, lambda r: r["rss_peak_kib"] - r["rss_before_kib"] + r.get("server_pss_peak_kib", 0)) / 1024

    def total_mib(runs: list[dict]) -> str:
        writer = "write" in runs[0] and runs[0]["system"].startswith("openCacheDB")
        client = med(runs, lambda r: r["rss_peak_kib"] + (r["write"]["rss_peak_kib"] if writer else 0)) / 1024
        server = med(runs, lambda r: r["server_pss_peak_kib"]) / 1024
        return f"{client + server:,.0f}" + (f" ({server:,.0f})" if server else "")

    def ingest_cpu(r: dict) -> float:
        if "settled_cpu_seconds" in r:
            return r["settled_cpu_seconds"]
        return sum(r[k] for k in ("client_cpu_seconds", "server_cpu_seconds", "settle_client_cpu_seconds",
                                  "settle_server_cpu_seconds"))

    def cpu_ms(runs: list[dict]) -> float:
        return med(runs, lambda r: (r["client_cpu_seconds"] + r["server_cpu_seconds"]) * 1e3
                   / sum(map(len, r["latency_ms"].values())))

    out: list[str] = []

    # --- overview
    out += ["### Overview", ""]
    rows_ = []
    for rows in sizes:
        cell = {(phase, kw.get("queries")): dict(pick(rows, phase, **kw)) for phase, kw in (
            ("ingest", {"writers": 4}), ("read", {"readers": READERS, "queries": "analytics"}),
            ("read", {"readers": READERS, "queries": "point"}), ("mixed", {}))}
        for s in ORDER:
            w = cell["ingest", None].get(s)
            if w:
                rows_.append([f"{rows:,}", s, num(med(w, lambda r: rows / r["seconds"])),
                              num(rate(cell["read", "analytics"][s])), num(rate(cell["read", "point"][s])),
                              num(rate(cell["mixed", None][s])), total_mib(cell["read", "analytics"][s]),
                              f"{med(w, lambda r: r['disk_bytes']) / 1e6:,.1f}"])
    out += table(["Rows", "System", "Write, 4 writers, rows/s", f"Analytics, {READERS} readers, q/s",
                  f"Point reads, {READERS} readers, q/s", "Reads during ingest, q/s",
                  "Peak memory reading, MiB (server)", "Disk MB"], rows_, 1)

    # --- writing
    out += ["### Writing", ""]
    rows_ = []
    for rows in sizes:
        for w in (1, 4):
            for s, runs in pick(rows, "ingest", writers=w):
                speed = [rows / r["seconds"] for r in runs]
                size = med(runs, lambda r: r["disk_bytes"])
                rows_.append([f"{rows:,}", str(w), s,
                              f"{statistics.median(speed):,.0f} ({min(speed):,.0f} to {max(speed):,.0f})",
                              f"{med(runs, lambda r: rows / r['settled_seconds']):,.0f}", three(latencies(runs)),
                              num(engine_mib(runs)), num(med(runs, ingest_cpu) / rows * 1e6),
                              num(med(runs, lambda r: r["device_bytes"]) / rows), f"{size / 1e6:,.1f}",
                              f"{csv_per_row * rows / size:.1f}×"])
    out += table(["Rows", "Writers", "System", "Rows/s confirmed, median (min to max)", "Rows/s until settled",
                  "Commit ms p50 / p95 / p99", "Memory MiB", "CPU s per million rows", "Bytes written per row",
                  "Disk MB", "Smaller than CSV"], rows_, 2)

    # --- reading
    names = list(ANALYTICS)
    for readers in (1, READERS):
        out += [f"### Analytics, {readers} reader{'s' * (readers > 1)}", ""]
        rows_ = [[f"{rows:,}", s, *(three(latencies(runs, n)) for n in names), num(rate(runs)), num(cpu_ms(runs)),
                  total_mib(runs)]
                 for rows in sizes for s, runs in pick(rows, "read", readers=readers, queries="analytics")]
        out += table(["Rows", "System", *(f"{n} ms" for n in names), "Queries/s", "CPU ms per query",
                      "Peak memory MiB (server)"], rows_, 1)
    out += ["### Point reads", ""]
    rows_ = []
    for rows in sizes:
        one, many = (dict(pick(rows, "read", readers=r, queries="point")) for r in (1, READERS))
        rows_ += [[f"{rows:,}", s, three(latencies(one[s], "point")), num(rate(one[s])),
                   three(latencies(many[s], "point")), num(rate(many[s])), num(cpu_ms(many[s]))] for s in one]
    out += table(["Rows", "System", "1 reader ms", "1 reader q/s", f"{READERS} readers ms", f"{READERS} readers q/s",
                  "CPU ms per query"], rows_, 1)

    names = [*ANALYTICS, "point"]
    out += [f"### Reads by {READERS} readers during ingest", ""]
    rows_, writes = [], []
    for rows in sizes:
        for s, runs in pick(rows, "mixed"):
            rows_.append([f"{rows:,}", s, *(three(latencies(runs, n)) for n in names), num(rate(runs)), total_mib(runs)])
            reached = med(runs, lambda r: len(r["write"]["latency_ms"]) * BATCH / r["write"]["seconds"])
            writes.append([f"{rows:,}", s, three([v for r in runs for v in r["write"]["latency_ms"]]), f"{reached:,.0f}"])
    out += table(["Rows", "System", *(f"{n} ms" for n in names), "Queries/s", "Peak memory MiB (server)"], rows_, 1)
    out += ["### Writes during these reads", ""]
    out += table(["Rows", "System", "Commit ms p50 / p95 / p99", "Rows/s reached"], writes, 1)

    # --- openCacheDB: how fresh, how expensive to open
    rows_ = []
    for rows in sizes:
        fresh, opened = pick(rows, "fresh"), pick(rows, "open")
        if fresh and opened:
            runs = fresh[0][1]
            new, idle = ([v for r in runs for v in r[k]] for k in ("new_ms", "idle_ms"))
            rows_.append([f"{rows:,}", " / ".join(f"{q(idle, p) * 1e3:.0f}" for p in (50, 95, 99)), three(new),
                          three(latencies(opened[0][1]))])
    out += ["### openCacheDB: seeing new rows", ""]
    out += table(["Rows", "Nothing new, µs p50 / p95 / p99", "New batch, ms p50 / p95 / p99",
                  "For comparison: opening a scope, ms"], rows_, -1)

    # --- where others are strong
    out += ["### Updates of single rows", ""]
    rows_ = []
    for rows in sizes:
        one, many = (dict(pick(rows, "updates", readers=r)) for r in (1, READERS))
        rows_ += [[f"{rows:,}", s, *(f for runs in (one[s], many[s]) for f in (
            three(latencies(runs)), num(med(runs, lambda r: len(r["latency_ms"]) / r["seconds"]))))] for s in one]
    out += table(["Rows", "System", "1 client ms", "1 client updates/s", f"{READERS} clients ms",
                  f"{READERS} clients updates/s"], rows_, 1)
    out += ["### Join of three tables over all tenants", ""]
    rows_ = [[f"{rows:,}", s, three(latencies(runs)),
              num(med(runs, lambda r: (r["client_cpu_seconds"] + r["server_cpu_seconds"]) * 1e3 / len(r["latency_ms"])))]
             for rows in sizes for s, runs in pick(rows, "join")]
    out += table(["Rows", "System", "ms p50 / p95 / p99", "CPU ms per query"], rows_, 1)

    # --- limits
    names_ = {"seq_write_bytes_per_s": ("Sequential write, 4 threads", 1e9, "GB/s"),
              "seq_read_bytes_per_s": ("Sequential read, 4 threads", 1e9, "GB/s"),
              "random_read_4k_per_s": ("Random 4 KiB reads, 32 threads", 1, "/s"),
              "random_read_4k_ms": ("Random 4 KiB read, one at a time", 1, "ms"),
              "fdatasync_append_64k_ms": ("64 KiB append + fdatasync", 1, "ms"),
              "fdatasync_overwrite_64k_ms": ("64 KiB overwrite + fdatasync", 1, "ms"),
              "fdatasync_overwrite_64k_4_threads_per_s": ("The same, 4 threads", 1, "/s"),
              "memory_read_bytes_per_s_1": ("Memory read, 1 core", 1e9, "GB/s"),
              "memory_read_bytes_per_s_4": ("Memory read, 4 cores", 1e9, "GB/s"),
              "memory_copy_bytes_per_s_4": ("Memory copy, 4 cores", 1e9, "GB/s"),
              "socket_round_trip_ms": ("Unix socket round trip", 1e-3, "µs")}
    out += ["### This machine", ""]
    out += table(["What", "Measured"], [[label, f"{num(hw[k] / by)} {unit}"] for k, (label, by, unit) in names_.items()], 0)

    commit_limit = hw["fdatasync_overwrite_64k_4_threads_per_s"] * BATCH
    out += ["### Writing against the limit", "",
            f"Commit limit: {commit_limit / 1e6:.1f} million rows/s. Smallest size: "
            f"{raw['entropy_bytes_per_row']:.1f} bytes per row; CSV: {csv_per_row:.1f}.", ""]
    rows_ = []
    for rows in sizes:
        for s, runs in pick(rows, "ingest", writers=4):
            confirmed, settled = (med(runs, lambda r, k=k: rows / r[k]) for k in ("seconds", "settled_seconds"))
            per_row = med(runs, lambda r: r["device_bytes"]) / rows
            disk_limit = hw["seq_write_bytes_per_s"] / per_row
            size = med(runs, lambda r: r["disk_bytes"]) / rows
            commit = "no fsync per commit" if "everysec" in s else f"{confirmed / commit_limit:.1%}"
            rows_.append([f"{rows:,}", s, commit, num(per_row), f"{disk_limit / 1e6:.1f}",
                          f"{settled / disk_limit:.1%}", f"{size:.1f}", f"{raw['entropy_bytes_per_row'] / size:.0%}"])
    out += table(["Rows", "System", "Confirmed: share of commit limit", "Bytes written per row",
                  "Disk limit at that, million rows/s", "Settled: share of disk limit", "Bytes per row at rest",
                  "Share of smallest size"], rows_, 1)

    out += ["### Reading against the limit", ""]
    rows_ = []
    for rows in sizes:
        n = rows / TENANTS
        # Bytes that have to be looked at if a column is one plain array: 8 per number, 2 per dictionary code,
        # 1 per event, one bit per flag. The two long queries start at a random day, so half the rows on average.
        # last_20 needs only 20 rows with an index.
        touched = {"window": n / DAYS * (8 + 8 + 1 / 8), "top_cost": n / 2 * (8 + 1 + 2 + 8),
                   "daily_p95": n / 2 * (8 + 8), "last_20": 20 * (8 + 8 + 1 / 8)}
        limit = hw["memory_read_bytes_per_s_4"] / statistics.mean(touched.values())
        ping, point = (dict(pick(rows, "read", readers=READERS, queries=k)) for k in ("ping", "point"))
        for s, runs in pick(rows, "read", readers=READERS, queries="analytics"):
            base = s.split(",")[0]
            rows_.append([f"{rows:,}", s, f"{limit:,.0f}", num(rate(runs)), f"{rate(runs) / limit:.2%}",
                          num(rate(ping[base])), f"{rate(runs) / rate(ping[base]):.1%}",
                          f"{rate(point[s]) / rate(ping[base]):.0%}"])
    out += table(["Rows", "System", "Memory limit, q/s", "Analytics reached, q/s", "Share", "Empty query, q/s",
                  "Analytics: share of empty query", "Point read: share of empty query"], rows_, 1)
    return "\n".join(out)
