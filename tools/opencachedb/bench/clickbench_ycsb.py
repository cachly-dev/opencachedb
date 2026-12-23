"""ClickBench queries and YCSB A and C under the native load generator. See CLICKBENCH_YCSB.md.

ClickBench runs on openCacheDB, DuckDB and PostgreSQL, YCSB on all six systems. This file only starts the systems, checks
that they give the same answers and prints the tables; everything timed happens in native/. Every number is measured in
this run. A system that is not installed stops it.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import duckdb

import common as v1
from point import BATCH, NATIVE, RELAXED, SETUPS, TENANTS, TOOL, generate, locked_version, rust, started
from run import environment
from systems import local_postgres

CLIENTS = (1, 8)
# System, label, last argument of `hits` in native/src/main.rs.
READERS = {
    "openCacheDB": (("openCacheDB, scan", "1024"), ("openCacheDB, scan, default cache of 64 MiB", "default"),
                    ("openCacheDB, files through DuckDB SQL", "sql")),
    "DuckDB": (("DuckDB", "-"),),
    "PostgreSQL": (("PostgreSQL", "-"),),
}
QUERIES = {1: "`COUNT(*)`", 2: "`COUNT(*)`, filter on a rare value", 3: "`SUM`, `COUNT`, `AVG`",
           5: "`COUNT(DISTINCT UserID)`", 8: "filter, `GROUP BY` few groups", 9: "`COUNT(DISTINCT)` per region, top 10",
           16: "`GROUP BY UserID`, top 10", 21: "`LIKE '%google%'`", 34: "`GROUP BY URL`, top 10",
           43: "two days of one site, per minute"}
ORDER = ("openCacheDB", "RocksDB", "DuckDB", "Valkey", "Redis", "PostgreSQL")

# From ClickBench's own Parquet files, every n-th row of them, to the schema of openCacheDB; native/src/hits.rs says which column is which.
REAL = """SELECT epoch_ms(make_timestamp(EventTime * 1000000)) AS ts_ms, 'query' AS event,
    CASE WHEN strlen(left(u, 128)) <= 128 THEN left(u, 128) ELSE left(u, 32) END AS query_hash, IsRefresh <> 0 AS hit,
    RegionID::UBIGINT AS latency_us, AdvEngineID::UBIGINT AS cost_tokens,
    (UserID & 9223372036854775807)::UBIGINT AS lesson_row_id, ResolutionWidth::UBIGINT AS injected_tokens,
    CounterID::UBIGINT AS prevented_tokens, DontCountHits <> 0 AS prevented_error
    FROM (SELECT EventTime, IsRefresh, RegionID, AdvEngineID, UserID, ResolutionWidth, CounterID, DontCountHits,
        coalesce(try(decode(URL::BLOB)), '') AS u, row_number() OVER () - 1 AS n FROM read_parquet({files}))
    WHERE n % (SELECT count(*) // {rows} FROM read_parquet({files})) = 0 AND n // (SELECT count(*) // {rows}
        FROM read_parquet({files})) < {rows} ORDER BY EventTime, n"""

# Without them: July 2013 in order of time, skewed users, addresses, regions and sites. hash() repeats itself every time.
SYNTHETIC = """WITH r AS (SELECT i, hash(i) AS h, hash(i, 1) % 1000000 / 1e6 AS a, hash(i, 2) % 1000000 / 1e6 AS b,
    hash(i, 3) % 1000000 / 1e6 AS c, hash(i, 4) % 1000000 / 1e6 AS d FROM range({rows}) t(i)),
    k AS (SELECT *, hash(floor(b * b * {rows} / 4)::BIGINT, 6) AS p FROM r)
    SELECT 1372636800000 + (i * (31 * 86400.0 / {rows}))::BIGINT * 1000 AS ts_ms, 'query' AS event,
    'http://' || (CASE WHEN p % 5000 = 0 THEN 'google' ELSE 'site-' || p % 3000 END) || '.example/'
        || (CASE p % 4 WHEN 0 THEN 'catalog/item' WHEN 1 THEN 'news/article' WHEN 2 THEN 'search/results' ELSE 'forum/topic' END)
        || '?id=' || p || (CASE WHEN p % 3 = 0 THEN '&ref=' || md5(p::VARCHAR) ELSE '' END) AS query_hash,
    h % 7 = 0 AS hit, floor(c * c * c * 5000)::UBIGINT AS latency_us,
    (CASE WHEN h % 160 = 0 THEN 1 + (h >> 20) % 18 ELSE 0 END)::UBIGINT AS cost_tokens,
    hash(floor(a * a * {rows} / 5)::BIGINT, 5) >> 1 AS lesson_row_id,
    [0, 1024, 1280, 1366, 1440, 1600, 1920][1 + ((h >> 30) % 7)::BIGINT]::UBIGINT AS injected_tokens,
    (CASE WHEN d < 0.007 THEN 62 ELSE floor(d * d * 100000) + 63 END)::UBIGINT AS prevented_tokens,
    (h >> 40) % 20 = 0 AS prevented_error FROM k ORDER BY i"""


def make_hits(path: Path, rows: int, files: list[Path]) -> dict:
    query = REAL.format(files=[str(f) for f in files], rows=rows) if files else SYNTHETIC.format(rows=rows)
    with duckdb.connect() as con:
        con.execute(f"SET TimeZone = 'UTC'; COPY ({query}) TO '{path}' (FORMAT parquet)")
        names = ("rows", "users", "urls", "url_bytes", "ads", "google", "site_62")
        found = con.execute(f"""SELECT count(*), count(DISTINCT lesson_row_id), count(DISTINCT query_hash),
            avg(strlen(query_hash)), count(*) FILTER (cost_tokens > 0), count(*) FILTER (contains(query_hash, 'google')),
            count(*) FILTER (prevented_tokens = 62) FROM '{path}'""").fetchone()
    if found[0] != rows:
        raise RuntimeError(f"{files} hold only {found[0]:,} rows, not {rows:,}")
    return dict(zip(names, found))


def note(text: str) -> None:
    print(time.strftime("%H:%M:%S"), text, file=sys.stderr, flush=True)


def same(rows: list) -> list:
    return [[round(v, 6) if isinstance(v, float) else v for v in r] for r in rows]


def clickbench(args: argparse.Namespace, work: Path, pg: dict) -> tuple[list[dict], dict]:
    out, data, folder = [], {}, work / "hits"
    for rows in args.hits_rows:
        source = work / "hits.parquet"
        data[rows] = make_hits(source, rows, args.hits)
        for run in range(args.runs):
            names, answers = list(READERS), {}
            for system in names[run % 3:] + names[:run % 3]:  # Nobody is always first.
                folder.mkdir()
                target = pg["dsn"] if system == "PostgreSQL" else str(folder / "db")
                server = pg["server"] if system == "PostgreSQL" else None

                def native(phase: str, *a: object) -> dict:
                    with v1.Meter(work, server) as m:
                        r = rust(TOOL, system, target, "fest", phase, *a, server=server)
                    return {**r, "server_pss_peak_kib": m.peak}

                note(f"{rows:>9} hits, run {run + 1}: {system}")
                out.append({"phase": "hits-load", "rows": rows, "run": run, "system": system, **native("hits-load", source)})
                for label, variant in READERS[system]:
                    r = native("hits", args.tries, args.cap, variant)
                    answers[label] = [same(q.pop("answer")) for q in r["queries"]]
                    out.append({"phase": "hits", "rows": rows, "run": run, "system": label, **r})
                shutil.rmtree(folder)
            first = answers["DuckDB"]
            if not all(first) or any(a != first for a in answers.values()):
                raise RuntimeError(f"the systems disagree or find nothing: {json.dumps(answers)[:4000]}")
            data[rows]["answers"] = first
        source.unlink()
    return out, data


def ycsb(args: argparse.Namespace, work: Path, pg: dict) -> list[dict]:
    out, rows = [], args.records
    source = work / "source.parquet"
    generate(source, rows)
    tools = {s: TOOL for s in SETUPS}
    if args.also:
        tools = {"openCacheDB": TOOL, f"openCacheDB, {args.also[0]}": Path(args.also[1]), **tools}
    names = list(tools)
    for run in range(args.runs):
        shift, points = run * len(names) // args.runs, {}
        for setup in names[shift:] + names[:shift]:
            system = setup.split(",")[0]
            with started(setup, work, args, pg) as (target, pid, disk):

                def native(phase: str, *a: object, strict: bool = True) -> dict:
                    with v1.Meter(work, pid) as m:
                        r = rust(tools[setup], system, target, "fest" if strict else "locker", phase, *a, server=pid)
                    return {**r, "server_pss_peak_kib": m.peak}

                def add(phase: str, result: dict, label: str = setup, **kw) -> None:
                    note(f"{phase}, run {run + 1}: {label} {kw or ''}")
                    out.append({"phase": phase, "rows": rows, "run": run, "system": label, **kw, **result})

                loaded = native("load", source, BATCH, 4)
                native("settle")
                add("load", {**loaded, "disk_bytes": disk()})
                points[setup] = native("agree", rows)["points"]
                for phase in ("ycsb-c", "ycsb-a"):
                    for n in CLIENTS:
                        add(phase, {**native(phase, rows, n, args.seconds), "disk_bytes": disk()}, clients=n)
                if system in RELAXED:
                    add("ycsb-a", {**native("ycsb-a", rows, CLIENTS[-1], args.seconds, strict=False), "disk_bytes": disk()},
                        f"{setup}, {RELAXED[system]}", clients=CLIENTS[-1])
        if len(set(points.values())) != 1:
            raise RuntimeError(f"the systems disagree about single rows: {points}")
    source.unlink()
    return out


# ------------------------------------------------------------------ tables


def markdown(doc: dict) -> str:
    out: list[str] = []

    def groups(phase: str, **kw) -> list[tuple[str, list[dict]]]:
        g: dict[str, list[dict]] = {}
        for r in doc["results"]:
            if r["phase"] == phase and all(r.get(k) == v for k, v in kw.items()):
                g.setdefault(r["system"], []).append(r)
        labels = [label for readers in READERS.values() for label, _ in readers]
        return sorted(g.items(), key=lambda x: (ORDER.index(x[0].split(",")[0]),
                                                labels.index(x[0]) if x[0] in labels else x[0].count(","), x[0]))

    def med(runs: list[dict], f) -> float:
        return statistics.median(map(f, runs))

    def spread(runs: list[dict], f) -> str:
        v = sorted(map(f, runs))
        return f"{v[0]:,.0f} to {v[-1]:,.0f}"

    def table(title: str, head: list[str], rows: list[list[str]]) -> None:
        if rows:
            out.extend([f"### {title}", "", "| " + " | ".join(head) + " |", "|---|" + "---:|" * (len(head) - 1),
                        *("| " + " | ".join(r) + " |" for r in rows), ""])

    def mib(g: list[dict]) -> str:
        server = med(g, lambda x: x["server_pss_peak_kib"]) / 1024
        return f"{med(g, lambda x: x['rss_peak_kib']) / 1024:,.0f}" + (f" + {server:,.0f}" if server else "")

    def ms(v: float) -> str:
        return f"{v:,.0f}" if v >= 100 else f"{v:.1f}" if v >= 10 else f"{v:.2f}" if v >= 0.1 else f"{v:.4f}"

    for rows in sorted({r["rows"] for r in doc["results"] if r["phase"] == "hits"}):
        g = groups("hits", rows=rows)
        for title, value in ((f"ClickBench queries, {rows:,} rows, warm, ms", lambda q: statistics.median(q["ms"])),
                             (f"ClickBench queries, {rows:,} rows, first execution after opening, ms", lambda q: q["first_ms"])):
            cells = {s: [med(runs, lambda r: value(r["queries"][i])) for i in range(len(QUERIES))] for s, runs in g}
            lines = [[f"Q{nr} {text}", *(ms(cells[s][i]) for s, _ in g)] for i, (nr, text) in enumerate(QUERIES.items())]
            lines.append(["**Sum**", *(f"**{ms(sum(cells[s]))}**" for s, _ in g)])
            best = [min(c[i] for c in cells.values()) for i in range(len(QUERIES))]
            # ClickBench's summary: how many times slower than the best, with 10 ms added so that tiny times do not decide.
            lines.append(["**Relative to the best**", *(
                f"**× {math.exp(statistics.fmean(math.log((t + 10) / (b + 10)) for t, b in zip(cells[s], best))):.2f}**"
                for s, _ in g)])
            table(title, ["Query", *(s for s, _ in g)], lines)
        table(f"ClickBench resources while querying, {rows:,} rows",
              ["System", "CPU s, all 10 queries once", "Peak memory MiB, client + server"],
              [[s, f"{med(x, lambda r: sum(q['cpu_seconds'] for q in r['queries'])):.2f}", mib(x)] for s, x in g])
        table(f"ClickBench loading, {rows:,} rows",
              ["System", "Load s", "until compacted or indexed, s", "CPU s", "Peak memory MiB, client + server",
               "of it source rows", "Disk MB"],
              [[s, f"{med(x, lambda r: r['seconds']):.2f}", f"{med(x, lambda r: r['settled_seconds']):.2f}",
                f"{med(x, lambda r: r['cpu_seconds']):.1f}", mib(x), f"{med(x, lambda r: r['rss_before_kib']) / 1024:,.0f}",
                f"{med(x, lambda r: r['disk_bytes']) / 1e6:,.1f}"] for s, x in groups("hits-load", rows=rows)])

    def rate(r: dict) -> float:
        return r["ops"] / r["seconds"]

    def lat(g: list[dict], prefix: str = "") -> str:
        return " / ".join(f"{med(g, lambda r: r[f'{prefix}p{p}']):.4f}" for p in (50, 95, 99))

    def cpu(g: list[dict]) -> str:
        return f"{med(g, lambda r: r['cpu_seconds'] / r['ops'] * 1e6):,.1f}"

    for n in CLIENTS[::-1]:
        clients = f"{n} client{'s' * (n > 1)}"
        table(f"YCSB-C, 100 % reads, {clients}",
              ["System", "Ops/s", "min to max", "Read ms p50 / p95 / p99", "CPU µs per op", "Peak memory MiB, client + server"],
              [[s, f"{med(g, rate):,.0f}", spread(g, rate), lat(g), cpu(g), mib(g)] for s, g in groups("ycsb-c", clients=n)])
        table(f"YCSB-A, 50 % reads, 50 % updates, {clients}",
              ["System", "Ops/s", "min to max", "Read ms p50 / p95 / p99", "Update ms p50 / p95 / p99", "CPU µs per op",
               "Peak memory MiB, client + server", "Disk MB after"],
              [[s, f"{med(g, rate):,.0f}", spread(g, rate), lat(g, "read_"), lat(g, "update_"), cpu(g), mib(g),
                f"{med(g, lambda r: r['disk_bytes']) / 1e6:,.0f}"] for s, g in groups("ycsb-a", clients=n)])
    table("YCSB loading, 4 writers, packages of 1,000 rows",
          ["System", "Rows/s, confirmed", "Peak memory MiB, client + server", "of it source rows", "Disk MB"],
          [[s, f"{med(g, lambda r: r['rows'] / r['seconds']):,.0f}", mib(g),
            f"{med(g, lambda r: r['rss_before_kib']) / 1024:,.0f}", f"{med(g, lambda r: r['disk_bytes']) / 1e6:,.1f}"]
           for s, g in groups("load")])
    return "\n".join(out).rstrip() + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", choices=("clickbench", "ycsb"), help="run one of the two")
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--hits", type=Path, nargs="+", default=[], help="ClickBench's hits_*.parquet; without them rows are generated")
    p.add_argument("--hits-rows", type=int, nargs="+", default=[1_000_000, 5_000_000])
    p.add_argument("--tries", type=int, default=20, help="warm executions per query")
    p.add_argument("--cap", type=float, default=5, help="most seconds per query, but at least 3 executions")
    p.add_argument("--records", type=int, default=1_000_000, help="YCSB recordcount")
    p.add_argument("--seconds", type=float, default=5, help="per YCSB cell, after a fifth of it as warm-up")
    p.add_argument("--also", nargs=2, metavar=("NAME", "PROGRAM"),
                   help="also run YCSB with an ocdb-native built against another version of openCacheDB")
    p.add_argument("--valkey", default="valkey-server", help="program to start")
    p.add_argument("--redis", default="redis-server", help="program to start")
    p.add_argument("--work-dir", type=Path, help="parent of the temporary data folder; decides which disk is measured")
    p.add_argument("--out", type=Path, default=Path("clickbench-ycsb.json.gz"))
    p.add_argument("--report", type=Path, help="only print the tables of an earlier results file")
    args = p.parse_args()
    if args.report:
        print(markdown(json.loads(gzip.decompress(args.report.read_bytes()))), end="")
        return
    if args.records % (BATCH * TENANTS):
        p.error(f"--records must be a multiple of {BATCH * TENANTS}")
    subprocess.run(["cargo", "build", "--release", "--locked"], cwd=NATIVE, check=True)
    with tempfile.TemporaryDirectory(prefix="ocdb-std-", dir=args.work_dir) as tmp:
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
            results, data = clickbench(args, work, pg) if args.only != "ycsb" else ([], {})
            if args.only != "clickbench":
                results += ycsb(args, work, pg)
            doc = {"environment": env, "hits": data, "real_hits": [f.name for f in args.hits], "results": results,
                   "settings": {k: v for k, v in vars(args).items() if isinstance(v, (int, float)) or k == "hits_rows"}}
    slim = json.loads(json.dumps(doc), parse_float=lambda f: float(f"{float(f):.5g}"))
    args.out.write_bytes(gzip.compress(json.dumps(slim).encode(), mtime=0))
    print(markdown(doc), end="")


if __name__ == "__main__":
    main()
