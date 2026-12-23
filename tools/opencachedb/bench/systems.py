"""The five systems. Each one loads the same batches and answers the same queries."""

from __future__ import annotations

import contextlib
import getpass
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import duckdb
import pyarrow as pa
from common import BATCH, COLUMNS, MIXED_RATE, QUERIES, run_writers, source_batches

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))
from opencachedb.scope import EVENTS, ScopePool, TenantScope, _event_files  # noqa: E402

LOADER = REPO / "cortex-rs/target/release/examples/ocdb-load"
CACHE_ROWS = 2_000_000  # Per tenant; more than any size here has.
SYSTEMS = ("openCacheDB", "Valkey", "Redis", "DuckDB", "PostgreSQL")
IMAGES = {"Redis": ("redis:8", "redis-server"), "Valkey": ("valkey/valkey:9", "valkey-server")}


class OpenCacheDB:
    server = None

    def __init__(self, cfg: dict) -> None:
        self.work = Path(cfg["work"])
        self.root = self.work / "ocdb"
        self.mode = cfg.get("mode", "rows")
        self.pool: ScopePool | None = None

    def ingest(self, source: Path, writers: int, rate: float | None = None, ready=lambda: None) -> dict:
        ready()
        how = "columns" if self.mode == "columns" else "rows"
        cmd = [LOADER, self.root, source, str(BATCH), str(writers), how, *([str(rate)] if rate else [])]
        return json.loads(subprocess.run(cmd, check=True, capture_output=True, text=True).stdout)

    def reader(self, who: str):
        self.pool = self.pool or ScopePool(self.root, cache_rows=CACHE_ROWS if self.mode == "cached" else 0)
        scope, sql = self.pool.scope(who), {n: q.format(t="", p="$p") for n, q in QUERIES.items()}
        return lambda name, p: scope.query(sql[name], {} if name == "ping" else {"p": p}).rows

    def disk_bytes(self) -> int:
        """Files a new reader would open. Merged ones are deleted ten seconds later."""
        return sum(f.stat().st_size for home in self.root.iterdir() if (home / EVENTS).is_dir()
                   for f in _event_files(home))


class DuckDB:
    server = None

    def __init__(self, cfg: dict) -> None:
        self.work, self.sorted = Path(cfg["work"]), cfg.get("mode") == "sorted"
        self.file = self.work / ("sorted.duckdb" if self.sorted else "bench.duckdb")
        self.con = duckdb.connect(str(self.file))
        self.con.execute("CREATE TABLE IF NOT EXISTS usage_events ("
                         + ", ".join(f"{c} {t}" for c, t in COLUMNS.items()) + ")")

    def ingest(self, source: Path, writers: int, rate: float | None = None, ready=lambda: None) -> dict:
        cursors = [self.con.cursor() for _ in range(writers)]

        def commit(w: int, batch: pa.Table) -> None:
            cursors[w].execute("INSERT INTO usage_events SELECT * FROM batch")

        return run_writers(source_batches(source), writers, commit, rate, ready)

    def sort_from(self, source: Path) -> None:
        self.con.execute(f"INSERT INTO usage_events SELECT * FROM '{source}' ORDER BY tenant_id, ts_ms")
        self.settle()

    def settle(self) -> None:
        self.con.execute("CHECKPOINT")

    def reader(self, who: str):
        cur, sql = self.con.cursor(), {n: q.format(t="tenant_id = $t AND", p="$p") for n, q in QUERIES.items()}
        return lambda name, p: cur.execute(sql[name], {} if name == "ping" else {"t": who, "p": p}).fetchall()

    def updater(self, who: str):
        cur = self.con.cursor()

        def update(ts: int, value: int) -> None:
            while True:
                try:
                    cur.execute("UPDATE usage_events SET latency_us = $v WHERE tenant_id = $t AND ts_ms = $p",
                                {"v": value, "t": who, "p": ts})
                    return
                except duckdb.TransactionException:  # Conflict with another writer; the caller has to retry.
                    pass
        return update

    def dimensions(self) -> None:
        for sql in DIMENSIONS:
            self.con.execute(sql.replace("generate_series(0, 4999)", "range(5000)")
                             .replace("generate_series(0, 9)", "range(10)"))

    def join(self) -> list:
        return self.con.execute(JOIN).fetchall()

    def disk_bytes(self) -> int:
        return sum(f.stat().st_size for f in self.work.glob(self.file.name + "*"))


DIMENSIONS = (
    "DROP TABLE IF EXISTS lessons", "DROP TABLE IF EXISTS tenants",
    "CREATE TABLE lessons AS SELECT i AS id, 'area-' || (i % 20) AS area FROM generate_series(0, 4999) t(i)",
    "CREATE TABLE tenants AS SELECT 'tenant-' || i AS id, 'plan-' || (i % 3) AS plan FROM generate_series(0, 9) t(i)",
)
JOIN = ("SELECT t.plan, l.area, count(*), sum(e.injected_tokens) FROM usage_events e "
        "JOIN lessons l ON l.id = e.lesson_row_id JOIN tenants t ON t.id = e.tenant_id GROUP BY 1, 2 ORDER BY 1, 2")


class PostgreSQL:
    def __init__(self, cfg: dict) -> None:
        import psycopg
        self.connect = lambda: psycopg.connect(cfg["dsn"], autocommit=True, options="-c search_path=ocdb_bench")
        self.server = cfg["server"]

    def reset(self) -> None:
        types = {"VARCHAR": "text", "BIGINT": "bigint", "UBIGINT": "bigint", "BOOLEAN": "boolean"}
        with self.connect() as con:
            con.execute("DROP SCHEMA IF EXISTS ocdb_bench CASCADE")
            if not con.execute("SELECT 1 FROM pg_roles WHERE rolname = 'ocdb_bench_app'").fetchone():
                con.execute("CREATE ROLE ocdb_bench_app")
            con.execute("CREATE SCHEMA ocdb_bench")
            con.execute("CREATE TABLE usage_events (" + ", ".join(f"{c} {types[t]}" for c, t in COLUMNS.items()) + ")")
            con.execute("CREATE INDEX ON usage_events (tenant_id, ts_ms)")
            con.execute("ALTER TABLE usage_events ENABLE ROW LEVEL SECURITY")
            con.execute("CREATE POLICY own ON usage_events USING (tenant_id = current_setting('app.tenant_id'))")
            con.execute("GRANT USAGE ON SCHEMA ocdb_bench TO ocdb_bench_app")
            con.execute("GRANT SELECT ON usage_events TO ocdb_bench_app")
            con.execute("CHECKPOINT")

    def ingest(self, source: Path, writers: int, rate: float | None = None, ready=lambda: None) -> dict:
        import pyarrow.csv as pc
        options = pc.WriteOptions(include_header=False)

        def text(batch: pa.Table) -> bytes:
            out = pa.BufferOutputStream()
            pc.write_csv(batch, out, options)
            return out.getvalue().to_pybytes()

        # Encoded before the clock starts, which favours PostgreSQL.
        batches = [text(b) for b in source_batches(source)]
        cons = [self.connect() for _ in range(writers)]

        def commit(w: int, batch: bytes) -> None:
            with cons[w].cursor().copy("COPY usage_events FROM STDIN (FORMAT csv)") as copy:
                copy.write(batch)

        return run_writers(batches, writers, commit, rate, ready)

    def settle(self) -> None:
        with self.connect() as con:
            con.execute("VACUUM ANALYZE usage_events")
            con.execute("CHECKPOINT")

    def reader(self, who: str):
        con = self.connect()
        con.execute("SELECT set_config('app.tenant_id', %s, false)", [who])
        con.execute("SET ROLE ocdb_bench_app")  # Not the owner, so row-level security applies.
        sql = {n: q.replace("% 86400000", "%% 86400000").format(t="", p="%(p)s") for n, q in QUERIES.items()}
        return lambda name, p: con.execute(sql[name], {"p": p}).fetchall()

    def updater(self, who: str):
        con = self.connect()
        return lambda ts, value: con.execute(
            "UPDATE usage_events SET latency_us = %s WHERE tenant_id = %s AND ts_ms = %s", [value, who, ts])

    def dimensions(self) -> None:
        with self.connect() as con:
            for sql in DIMENSIONS:
                con.execute(sql)
            con.execute("ANALYZE")

    def join(self) -> list:
        with self.connect() as con:
            return con.execute(JOIN).fetchall()

    def disk_bytes(self) -> int:
        with self.connect() as con:
            return con.execute("SELECT pg_total_relation_size('usage_events')").fetchone()[0]


# Row: [ts_ms, event, query_hash, hit, latency_us, cost_tokens, ...], packed with MessagePack.
# KEYS[1]: sorted set of the tenant's timestamps. ARGV: prefix of the row keys, parameter.
_SCAN = """
local function scan(from, to, visit)
  local ids = redis.call('ZRANGEBYSCORE', KEYS[1], from, to)
  for i = 1, #ids, 1000 do
    local keys = {}
    for j = i, math.min(i + 999, #ids) do keys[#keys + 1] = ARGV[1] .. ids[j] end
    for _, raw in ipairs(redis.call('MGET', unpack(keys))) do visit(cmsgpack.unpack(raw)) end
  end
end
local p = tonumber(ARGV[2])
"""
LUA = {
    "window": _SCAN + """
local n, hits, cost = 0, 0, false  -- false becomes NULL, like a SUM over nothing
scan(p, '(' .. string.format('%.0f', p + 86400000), function(r)
  n = n + 1
  if r[4] == true then hits = hits + 1 end
  if type(r[6]) == 'number' then cost = (cost or 0) + r[6] end
end)
return {{n, hits, cost}}""",
    "top_cost": _SCAN + """
local seen, out = {}, {}
scan(p - 2592000000, '+inf', function(r)
  if r[2] == 'query' then
    local g = seen[r[3]]
    if not g then g = {r[3], 0, 0}; seen[r[3]] = g; out[#out + 1] = g end
    g[2] = g[2] + 1; g[3] = g[3] + r[6]
  end
end)
table.sort(out, function(a, b) if a[3] ~= b[3] then return a[3] > b[3] end return a[1] < b[1] end)
local top = {}
for i = 1, math.min(20, #out) do top[i] = out[i] end
return top""",
    "daily_p95": _SCAN + """
local days, out = {}, {}
scan(p - 2592000000, '+inf', function(r)
  local day = r[1] - r[1] % 86400000
  local g = days[day]
  if not g then g = {day, 0, {}}; days[day] = g; out[#out + 1] = g end
  g[2] = g[2] + 1
  if type(r[5]) == 'number' then g[3][#g[3] + 1] = r[5] end
end)
table.sort(out, function(a, b) return a[1] < b[1] end)
for _, g in ipairs(out) do table.sort(g[3]); g[3] = g[3][math.ceil(#g[3] * 0.95)] end
return out""",
    "last_20": """
local out = {}
local ids = redis.call('ZREVRANGE', KEYS[1], 0, 19)
if #ids == 0 then return out end
for i, id in ipairs(ids) do ids[i] = ARGV[1] .. id end
for i, raw in ipairs(redis.call('MGET', unpack(ids))) do
  local r = cmsgpack.unpack(raw)
  out[i] = {r[1], r[4] and 1 or 0, r[5]}
end
return out""",
}


def resp(*args: bytes) -> bytes:
    return b"*%d\r\n" % len(args) + b"".join([b"$%d\r\n%s\r\n" % (len(a), a) for a in args])


class Redis:
    """One string per row, a sorted set per tenant for time ranges and one per query for the newest rows."""

    def __init__(self, cfg: dict) -> None:
        import redis
        self.client = lambda: redis.Redis(unix_socket_path=cfg["socket"], socket_timeout=600)
        self.server, self.data = cfg["server"], Path(cfg["data"])
        self.everysec = cfg.get("mode") == "everysec"

    def reset(self) -> None:
        c = self.client()
        c.flushall()
        c.config_set("appendfsync", "everysec" if self.everysec else "always")
        self.settle()

    @staticmethod
    def encode(batch: pa.Table) -> tuple[bytes, int]:
        import msgpack
        columns = [c.to_pylist() for c in batch.columns]
        who = columns[0][0].encode()
        rows, times, by_hash = [b"MSET"], [b"ZADD", b"z:" + who], {}
        for r in zip(*columns[1:]):
            ts = b"%d" % r[0]
            rows += (b"e:%s:%s" % (who, ts), msgpack.packb(r))
            times += (ts, ts)
            if r[2] is not None:
                by_hash.setdefault(r[2], []).extend((ts, ts))
        commands = [rows, times, *([b"ZADD", b"q:%s:%s" % (who, h.encode()), *v] for h, v in by_hash.items())]
        # MULTI makes the batch atomic, as in the other systems.
        return b"".join(resp(*c) for c in ([b"MULTI"], *commands, [b"EXEC"])), len(commands) + 2

    def ingest(self, source: Path, writers: int, rate: float | None = None, ready=lambda: None) -> dict:
        # Encoded before the clock starts, which favours Redis and Valkey.
        batches = [self.encode(b) for b in source_batches(source)]
        pool = [self.client().connection_pool.get_connection() for _ in range(writers)]

        def commit(w: int, batch: tuple[bytes, int]) -> None:
            pool[w].send_packed_command([batch[0]])
            for _ in range(batch[1] - 1):
                pool[w].read_response()
            if any(isinstance(r, Exception) for r in pool[w].read_response()):
                raise RuntimeError("a command of the batch failed")

        return run_writers(batches, writers, commit, rate, ready)

    def settle(self) -> None:
        """Rewrite the append-only file: the smallest form it has on disk."""
        c = self.client()

        def busy() -> bool:
            i = c.info("persistence")
            return i["aof_rewrite_in_progress"] or i["aof_rewrite_scheduled"]

        while busy():
            time.sleep(0.02)
        c.bgrewriteaof()
        while busy():
            time.sleep(0.02)

    def reader(self, who: str):
        import msgpack
        c = self.client()
        scripts = {n: c.register_script(s) for n, s in LUA.items()}
        row = f"e:{who}:"

        def text(v):
            return v.decode() if isinstance(v, bytes) else v

        def run(name: str, p: int | str) -> list:
            if name == "ping":
                return c.ping()
            if name == "point":
                r = msgpack.unpackb(c.get(f"{row}{p}"))
                return [(r[0], r[1], r[2], r[4], r[5])]
            key = f"q:{who}:{p}" if name == "last_20" else f"z:{who}"
            return [tuple(map(text, r)) for r in scripts[name](keys=[key], args=[row, p])]
        return run

    def updater(self, who: str):
        import msgpack
        c = self.client()
        # The whole row is replaced: a blind write, last one wins.
        return lambda ts, value: c.set(f"e:{who}:{ts}", msgpack.packb(
            (ts, "query", "00000000", True, value, 0, None, None, None, None)))

    def disk_bytes(self) -> int:
        return sum(f.stat().st_size for f in (self.data / "appendonlydir").iterdir())


CLASSES = {"openCacheDB": OpenCacheDB, "Valkey": Redis, "Redis": Redis, "DuckDB": DuckDB, "PostgreSQL": PostgreSQL}


# ----------------------------------------------------------------- servers


@contextlib.contextmanager
def local_postgres(work: Path):
    """A throwaway cluster from the installed binaries, reachable only through a socket in its own folder."""
    bins = sorted(Path("/usr/lib/postgresql").glob("*/bin"), key=lambda p: int(p.parent.name))
    found = shutil.which("initdb")
    bin_dir = bins[-1] if bins else Path(found).parent if found else None
    if not bin_dir:
        sys.exit("PostgreSQL is not installed; use --pg-dsn or --skip PostgreSQL")
    data = work / "pg"
    data.mkdir()
    prefix = []
    if os.geteuid() == 0:  # PostgreSQL refuses to run as root.
        shutil.chown(data, "postgres")
        prefix = ["runuser", "-u", "postgres", "--"]
    user = "postgres" if prefix else getpass.getuser()
    quiet = {"check": True, "stdout": subprocess.DEVNULL, "cwd": "/"}
    subprocess.run([*prefix, bin_dir / "initdb", "-D", data / "db", "-A", "trust", "-U", user], **quiet)
    options = f"-c listen_addresses='' -c unix_socket_directories={data} -c shared_buffers=1GB -c max_wal_size=4GB"
    ctl = [*prefix, bin_dir / "pg_ctl", "-D", data / "db", "-w"]
    subprocess.run([*ctl, "-l", data / "log", "-o", options, "start"], **quiet)
    try:
        yield {"dsn": f"host={data} user={user} dbname=postgres",
               "server": int((data / "db/postmaster.pid").read_text().split()[0])}
    finally:
        subprocess.run([*ctl, "-m", "fast", "stop"], **quiet)


@contextlib.contextmanager
def redis_server(name: str, work: Path):
    """The official image, but on the host's network, disk and process table, and without its seccomp filter."""
    image, binary = IMAGES[name]
    data = work / name.lower()
    shutil.rmtree(data, ignore_errors=True)
    data.mkdir()
    box = f"ocdb-bench-{os.getpid()}-{name.lower()}"
    subprocess.run(["docker", "run", "--rm", "-d", "--name", box, "--user", f"{os.getuid()}:{os.getgid()}",
                    "--network", "none", "--security-opt", "seccomp=unconfined", "-v", f"{data}:/data",
                    "--entrypoint", binary, image, "--port", "0", "--unixsocket", "/data/s", "--dir", "/data",
                    "--save", "", "--appendonly", "yes", "--appendfsync", "always"],
                   check=True, stdout=subprocess.DEVNULL)
    try:
        pid = subprocess.run(["docker", "inspect", "-f", "{{.State.Pid}}", box], check=True, capture_output=True,
                             text=True).stdout
        cfg = {"socket": str(data / "s"), "data": str(data), "server": int(pid)}
        for _ in range(100):
            if (data / "s").exists():
                break
            time.sleep(0.05)
        yield cfg
    finally:
        subprocess.run(["docker", "kill", box], stdout=subprocess.DEVNULL, check=False)
        while subprocess.run(["docker", "inspect", box], capture_output=True, check=False).returncode == 0:
            time.sleep(0.05)
        shutil.rmtree(data, ignore_errors=True)


__all__ = ["CLASSES", "IMAGES", "LOADER", "MIXED_RATE", "REPO", "SYSTEMS", "TenantScope", "local_postgres", "redis_server"]
