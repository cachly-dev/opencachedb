"""The version 0.5 matrix on keyed rows: all six systems, 1, 4 and 16 writers, and what is left after SIGKILL. See V05.md.

Same rules and same load generator as point.py; this file only starts the systems, checks that they agree and prints the
tables. ClickBench is measured by clickbench_ycsb.py. Every number is measured in this run.
"""

from __future__ import annotations

import argparse
import contextlib
import gzip
import json
import os
import random
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import common as v1
import psycopg
from point import BATCH, MANY, NATIVE, RELAXED, SETUPS, SYSTEMS, TENANTS, TOOL, generate, locked_version, rust, started
from systems import local_postgres

# Phase, clients, title, rows per request.
CELLS = (
    ("read", (1, 8), "Point reads", 1),
    ("readmany", (1, 8), f"Batch reads of {MANY} keys", MANY),
    ("ycsb-c", (1, 8), "YCSB-C, 100 % reads", 1),
    ("ycsb-a", (1, 4, 16), "YCSB-A, 50 % reads, 50 % updates", 1),
    ("update", (1, 4, 16), "Single upserts, confirmed after fsync", 1),
    ("updatemany", (1, 4, 16), f"Upserts of {MANY} rows, confirmed after fsync", MANY),
)
PG_OPTIONS = ("-c", "listen_addresses=", "-c", "shared_buffers=128MB")


def note(text: str) -> None:
    print(time.strftime("%H:%M:%S"), text, file=sys.stderr, flush=True)


def speed(args: argparse.Namespace, work: Path, pg: dict) -> list[dict]:
    out, rows, source = [], args.records, work / "source.parquet"
    generate(source, rows)
    tools = {s: TOOL for s in SETUPS}
    if args.also:
        tools = {"openCacheDB": TOOL, f"openCacheDB, {args.also[0]}": Path(args.also[1]), **tools}
    names = list(tools)
    for run in range(args.runs):
        shift, points = run * len(names) // args.runs, {}
        for setup in names[shift:] + names[:shift]:  # Nobody is always first.
            system = setup.split(",")[0]
            note(f"run {run + 1}: {setup}")
            with started(setup, work, args, pg) as (target, pid, disk):

                def native(phase: str, *a: object, strict: bool = True) -> dict:
                    with v1.Meter(work, pid) as m:
                        r = rust(tools[setup], system, target, "fest" if strict else "locker", phase, *a, server=pid)
                    return {**r, "server_pss_peak_kib": m.peak}

                def add(phase: str, result: dict, label: str = setup, **kw: object) -> None:
                    out.append({"phase": phase, "run": run, "system": label, **kw, **result})

                loaded = native("load", source, BATCH, 4)
                native("settle")
                add("load", {**loaded, "disk_bytes": disk()})
                points[setup] = native("agree", rows)["points"]
                for phase, clients, _, _ in CELLS:
                    for n in clients:
                        add(phase, native(phase, rows, n, args.seconds), clients=n)
                    if phase == "update" and system in RELAXED:
                        add(phase, native(phase, rows, clients[-1], args.seconds, strict=False),
                            f"{setup}, {RELAXED[system]}", clients=clients[-1])
                add("after", {"disk_bytes": disk()})
        if len(set(points.values())) != 1:
            raise RuntimeError(f"the systems disagree about single rows: {points}")
    source.unlink()
    return out


# ------------------------------------------------------------------- crashes


def until(ready: Callable[[], bool], what: str, seconds: float = 30) -> None:
    end = time.monotonic() + seconds
    while not ready():
        if time.monotonic() > end:
            raise RuntimeError(f"timeout: {what}")
        time.sleep(0.002)


def family(pid: int) -> list[int]:
    try:
        children = Path(f"/proc/{pid}/task/{pid}/children").read_text().split()
    except FileNotFoundError:
        return [pid]
    return [pid, *(p for c in children for p in family(int(c)))]


def kill(p: subprocess.Popen) -> None:
    """SIGKILL for the process and everything it started, all stopped first so that none of them can react."""
    pids = family(p.pid)
    for sig in (signal.SIGSTOP, signal.SIGKILL):
        for pid in pids:
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, sig)
    p.wait()
    # Orphans of PostgreSQL still hold its shared memory until they are gone.
    until(lambda: not any(Path(f"/proc/{q}/cmdline").exists() and Path(f"/proc/{q}/cmdline").read_bytes()
                          for q in pids), "killed processes are still there")


class Embedded:
    """The library lives in the writing process: that one is killed."""

    def __init__(self, system: str, folder: Path, args: argparse.Namespace) -> None:
        self.target = str(folder / "db")

    def start(self) -> None:
        pass

    def crash(self, writer: subprocess.Popen) -> None:
        kill(writer)

    def stop(self) -> None:
        pass


class Server(Embedded):
    """The server is killed, the writer sees its connection end."""

    def __init__(self, system: str, folder: Path, args: argparse.Namespace) -> None:
        self.folder, self.process = folder, None
        self.log = (folder / "log").open("w")
        if system == "PostgreSQL":
            bins = max(Path("/usr/lib/postgresql").glob("*/bin"), key=lambda p: int(p.parent.name))
            self.user = {"user": "postgres", "group": "postgres", "extra_groups": []} if os.geteuid() == 0 else {}
            data = folder / "pg"
            data.mkdir()
            if self.user:
                shutil.chown(data, "postgres", "postgres")
            subprocess.run([bins / "initdb", "-D", data / "db", "-A", "trust", "-U", "postgres"], check=True, cwd="/",
                           stdout=subprocess.DEVNULL, **self.user)
            self.command = [bins / "postgres", "-D", data / "db", "-c", f"unix_socket_directories={data}", *PG_OPTIONS]
            self.target = f"host={data} user=postgres dbname=postgres"
        else:
            self.user, self.target = {}, str(folder / "s")
            self.command = [getattr(args, system.lower()), "--port", "0", "--unixsocket", self.target, "--dir", folder,
                            "--save", "", "--appendonly", "yes", "--appendfsync", "always"]
        self.ready = self._postgres if system == "PostgreSQL" else self._resp

    def _postgres(self) -> bool:
        try:
            psycopg.connect(self.target).close()
            return True
        except psycopg.OperationalError:
            return False

    def _resp(self) -> bool:
        import socket
        with socket.socket(socket.AF_UNIX) as s:
            try:
                s.connect(self.target)
                s.sendall(b"PING\r\n")
                return s.recv(64).startswith(b"+PONG")  # -LOADING while it reads its log.
            except OSError:
                return False

    def start(self) -> None:
        self.process = subprocess.Popen(self.command, stdout=self.log, stderr=self.log, cwd="/", **self.user)

        def up() -> bool:
            if self.process.poll() is not None:
                raise RuntimeError(f"does not start again: {Path(self.log.name).read_text()[-2000:]}")
            return self.ready()
        until(up, "server")

    def crash(self, writer: subprocess.Popen) -> None:
        kill(self.process)
        writer.wait()

    def stop(self) -> None:
        if self.process and self.process.poll() is None:
            kill(self.process)
        self.log.close()


def crashes(system: str, args: argparse.Namespace, work: Path) -> dict:
    """Always on the same data: every start has to recover from the crash before it."""
    folder = work / f"crash-{system}"
    folder.mkdir()
    folder.chmod(0o755)
    rng, rounds, took, acked_total = random.Random(args.seed), [], [], 0
    box = (Embedded if system in SYSTEMS[:3] else Server)(system, folder, args)
    lost: list[str] = []

    def check(rounds: list[str]) -> list[int]:
        return rust(TOOL, system, box.target, "fest", "crash-check", *rounds)["found"]
    libs = {str(p.parent) for p in NATIVE.glob("target/**/libduckdb.so")} | {os.environ.get("DUCKDB_LIB_DIR", "")}
    env = {**os.environ, "LD_LIBRARY_PATH": ":".join(sorted(libs - {""}))}
    try:
        box.start()
        for r in range(args.crash):
            errors = (folder / "stderr").open("w+")
            w = subprocess.Popen([TOOL, system, box.target, "fest", "crash-write", str(r)], stdout=subprocess.PIPE,
                                 stderr=errors, text=True, env=env)
            lines = [w.stdout.readline()]
            if not lines[0]:
                raise RuntimeError(f"{system}, round {r}: the writer ended by itself: {(folder / 'stderr').read_text()}")
            with ThreadPoolExecutor(1) as reader:  # Reads on: a full pipe would stop the writers.
                rest = reader.submit(w.stdout.readlines)
                time.sleep(rng.uniform(0.0, 0.2))
                if w.poll() is not None:
                    raise RuntimeError(f"{system}, round {r}: the writer ended by itself: {(folder / 'stderr').read_text()}")
                box.crash(w)
                lines += rest.result()
            w.wait()
            errors.close()
            acked = [0, 0, 0, 0]
            for line in lines:
                if line.endswith(" .\n"):
                    writer, n, _ = line.split()
                    if int(n) != acked[int(writer)] + 1:
                        raise RuntimeError(f"confirmations out of order: {line}")
                    acked[int(writer)] = int(n)
            acked_total += sum(acked)
            t0 = time.perf_counter()
            box.start()
            found = check([f"{r}:{','.join(map(str, acked))}"])
            took.append((time.perf_counter() - t0) * 1e3)
            lost += [f"round {r}, writer {i}, confirmed {acked[i]}" for i, f in enumerate(found) if f < 0]
            # What was found counts as confirmed from now on.
            rounds.append((r, [max(f, a) for f, a in zip(found, acked)]))
            if r % 50 == 49:
                note(f"{system}: {r + 1} crashes, {acked_total:,} confirmed changes, {len(lost)} wrong")
        # Nothing may have vanished later either, in one of the recoveries that followed.
        late = 0
        for i in range(0, len(rounds), 100):
            part = rounds[i:i + 100]
            found = check([f"{r}:{','.join(map(str, a))}" for r, a in part])
            late += sum(f != a for f, a in zip(found, [n for _, a in part for n in a]))
    finally:
        box.stop()
        shutil.rmtree(folder)
    return {"phase": "crash", "system": system, "crashes": args.crash, "confirmed": acked_total, "wrong": lost[:20],
            "wrong_count": len(lost), "wrong_at_the_end": late, "restart_ms_p50": statistics.median(took),
            "restart_ms_max": max(took)}


# ------------------------------------------------------------------ tables


def markdown(doc: dict) -> str:
    out, data = [], doc["results"]

    def place(label: str) -> tuple[int, int, str]:
        return SYSTEMS.index(label.split(",")[0]), label.count(","), label

    def med(runs: list[dict], f: Callable[[dict], float]) -> float:
        return statistics.median(map(f, runs))

    def groups(phase: str, **kw: object) -> Iterator[tuple[str, list[dict]]]:
        g: dict[str, list[dict]] = {}
        for r in data:
            if r["phase"] == phase and all(r.get(k) == v for k, v in kw.items()):
                g.setdefault(r["system"], []).append(r)
        yield from sorted(g.items(), key=lambda x: place(x[0]))

    def table(title: str, head: list[str], rows: list[list[str]]) -> None:
        if rows:
            out.extend([f"### {title}", "", "| " + " | ".join(head) + " |", "|---|" + "---:|" * (len(head) - 1),
                        *("| " + " | ".join(r) + " |" for r in rows), ""])

    def mib(g: list[dict], field: str) -> str:
        server = med(g, lambda r: r["server_pss_peak_kib"]) / 1024
        return f"{med(g, lambda r: r[field]) / 1024:,.0f}" + (f" + {server:,.0f}" if server else "")

    for phase, clients, title, per in CELLS:
        for n in clients:
            def rate(r: dict, per: int = per) -> float:
                return r["ops"] * per / r["seconds"]
            lines = []
            for s, g in groups(phase, clients=n):
                v = sorted(map(rate, g))
                lines.append([s, f"{med(g, rate):,.0f}", f"{v[0]:,.0f} to {v[-1]:,.0f}",
                              " / ".join(f"{med(g, lambda r: r[f'p{p}']):.4f}" for p in (50, 95, 99)),
                              f"{med(g, lambda r: r['cpu_seconds'] / r['ops'] * 1e6):,.1f}"])
            table(f"{title}, {n} client{'s' * (n > 1)}",
                  ["System", "Rows/s" if per > 1 else "Ops/s", "min to max", "ms p50 / p95 / p99", "CPU µs per request"], lines)
    after = dict(groups("after"))
    table(f"Loading {doc['settings'].get('records', 0):,} rows, 4 writers, packages of {BATCH:,}, and what stays",
          ["System", "Rows/s, confirmed", "Peak RAM MiB, client + server", "of it source rows", "Disk MB",
           "Disk MB after all updates"],
          [[s, f"{med(g, lambda r: doc['settings']['records'] / r['seconds']):,.0f}", mib(g, "rss_peak_kib"),
            f"{med(g, lambda r: r['rss_before_kib']) / 1024:,.0f}", f"{med(g, lambda r: r['disk_bytes']) / 1e6:,.1f}",
            f"{med(after[s], lambda r: r['disk_bytes']) / 1e6:,.1f}"] for s, g in groups("load")])
    table("Peak RAM while reading and updating, MiB, client + server",
          ["System", "Point reads, 8 clients", "YCSB-A, 16 clients"],
          [[s, mib(g, "rss_peak_kib"), mib(dict(groups("ycsb-a", clients=16))[s], "rss_peak_kib")]
           for s, g in groups("read", clients=8)])
    table("After SIGKILL", ["System", "Crashes", "Confirmed changes", "Writers with lost or half changes",
                            "Restart and check, ms p50", "longest"],
          [[s, f"{r['crashes']}", f"{r['confirmed']:,}", f"{r['wrong_count'] + r['wrong_at_the_end']}",
            f"{r['restart_ms_p50']:,.0f}", f"{r['restart_ms_max']:,.0f}"] for s, [r] in groups("crash")])
    return "\n".join(out).rstrip() + "\n"


def environment(pg: dict, args: argparse.Namespace, work: Path) -> dict:
    def text(*command: object) -> str:
        return subprocess.run([str(c) for c in command], capture_output=True, text=True).stdout.strip()
    cpu = next(line.split(":")[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
               if line.startswith("model name"))
    with psycopg.connect(pg["dsn"]) as con:
        version = con.execute("SHOW server_version").fetchone()[0]
    return {"cpu": cpu, "cores": os.cpu_count(), "ram_mib": v1.kib("MemTotal", "", "meminfo") // 1024,
            "kernel": os.uname().release, "commit": text("git", "-C", NATIVE, "rev-parse", "HEAD"),
            "changed": bool(text("git", "-C", NATIVE, "status", "--porcelain", "--untracked-files=no")),
            "mount": text("findmnt", "-no", "FSTYPE,OPTIONS", "-T", work), "postgresql": version,
            "valkey": text(args.valkey, "--version"), "redis": text(args.redis, "--version"),
            "clients": {c: locked_version(c) for c in ("rocksdb", "librocksdb-sys", "duckdb", "redis", "postgres")}}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", choices=("speed", "crash"), help="run one of the two")
    p.add_argument("--records", type=int, default=1_000_000)
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--seconds", type=float, default=2, help="per cell, after a fifth of it as warm-up")
    p.add_argument("--crash", type=int, default=400, help="SIGKILLs per system")
    p.add_argument("--seed", type=int, default=5, help="for the moments of the SIGKILLs")
    p.add_argument("--also", nargs=2, metavar=("NAME", "PROGRAM"),
                   help="also measure an ocdb-native built against another version of openCacheDB")
    p.add_argument("--valkey", default="valkey-server", help="program to start")
    p.add_argument("--redis", default="redis-server", help="program to start")
    p.add_argument("--work-dir", type=Path, help="parent of the temporary data folder; decides which disk is measured")
    p.add_argument("--out", type=Path, default=Path("matrix.json.gz"))
    p.add_argument("--report", type=Path, nargs="+", help="only print the tables of earlier results files")
    args = p.parse_args()
    if args.report:
        docs = [json.loads(gzip.decompress(f.read_bytes())) for f in args.report]
        print(markdown({**docs[0], "results": [r for d in docs for r in d["results"]]}), end="")
        return
    if args.records % (BATCH * TENANTS):
        p.error(f"--records must be a multiple of {BATCH * TENANTS}")
    subprocess.run(["cargo", "build", "--release", "--locked"], cwd=NATIVE, check=True)
    with tempfile.TemporaryDirectory(prefix="ocdb-matrix-", dir=args.work_dir) as tmp:
        work = Path(tmp)
        work.chmod(0o755)  # The postgres user must reach its own folder below.
        with local_postgres(work) as pg:
            env = environment(pg, args, work)
            results = speed(args, work, pg) if args.only != "crash" else []
        if args.only != "speed":
            # Side by side: what is lost does not depend on speed, and the restart times are only a rough guide.
            with ThreadPoolExecutor(len(SYSTEMS)) as pool:
                results += pool.map(lambda s: crashes(s, args, work), SYSTEMS)
        doc = {"environment": env, "results": results,
               "settings": {k: v for k, v in vars(args).items() if isinstance(v, (int, float))}}
    slim = json.loads(json.dumps(doc), parse_float=lambda f: float(f"{float(f):.5g}"))
    args.out.write_bytes(gzip.compress(json.dumps(slim).encode(), mtime=0))
    print(markdown(doc), end="")


if __name__ == "__main__":
    main()
