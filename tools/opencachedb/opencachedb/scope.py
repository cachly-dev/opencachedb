"""Read one tenant and nothing else: the row-level-security equivalent for openCacheDB files.

A `TenantScope` runs arbitrary SELECT statements, including hostile ones. Four layers:

1. The tenant id is one safe path component, so it cannot leave its folder.
2. The files are listed here, not by SQL. Symbolic links are refused, and so is any file that holds a row of
   another tenant.
3. DuckDB itself may open only these files (`allowed_paths`), and its configuration is locked.
4. Only a single statement that reads is accepted (`guard.py`), and it runs in a read-only transaction. The views
   filter on `tenant_id` as well.

Time, memory and result size of each query are limited, see `Limits`.

A scope stays open and stays current: each query sees every batch confirmed before it started. New batches come from
the write-ahead log (`hot.py`) into a table in memory, so DuckDB does not have to start again.

The scope trusts whoever passes `tenant_id`, just as Postgres trusts whoever sets the RLS variable: take it from
the authenticated session, never from the request.
"""

from __future__ import annotations

import re
import threading
import time
from collections import OrderedDict
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, NamedTuple

import duckdb

from .guard import IsolationError, LimitExceeded, Limits, check_sql, fetch, watchdog
from .hot import ERASE, Tail

__all__ = ["IsolationError", "LimitExceeded", "Limits", "Result", "ScopePool", "TenantScope", "UnknownTenant"]

# Same rule as cortex_store::tenant_dir. fullmatch, because "$" would allow a trailing newline.
_TENANT = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9._-]{0,127}")
EVENTS = "usage_events"  # Batches written by opencachedb-ingest.
RECORDS = "records"  # Keyed rows written by opencachedb-hot: b = batch, d = single changes, c = compacted.
_RECORDS = re.compile(r"([bcd])-([0-9]{20})-[A-Za-z0-9_-]+\.parquet")
_BATCH = re.compile(r"[A-Za-z0-9_-]+\.parquet")
# Rows of the log segments lo to hi. A file with a wider range replaces every file inside it.
_RANGE = re.compile(r"s([0-9a-f]{16})-([0-9a-f]{16})\.parquet")
_HOT_COLUMNS = {
    "tenant_id": "VARCHAR", "ts_ms": "BIGINT", "event": "VARCHAR", "query_hash": "VARCHAR", "hit": "BOOLEAN",
    "latency_us": "UBIGINT", "cost_tokens": "UBIGINT", "lesson_row_id": "UBIGINT", "injected_tokens": "UBIGINT",
    "prevented_tokens": "UBIGINT", "prevented_error": "BOOLEAN"}
_TRIES = 20  # How often to start over when files are replaced or erased while we read them.
_MAX_FLUSHED = 50_000  # Rows kept in memory although they are in a Parquet file, before a rebuild is worth it.
MEMORY_LIMIT = "1GB"  # Per scope. DuckDB alone would take 80 % of the machine for each.
SNAPSHOT_TABLES = ("lessons", "temporal_edges", "claims_and_reputation", "cache_telemetry")
_SNAPSHOT = re.compile(r"[0-9]{13,20}")  # Folders written by opencachedb-export, named by milliseconds.


class UnknownTenant(IsolationError):
    """There is no data folder for this tenant."""


class Result(NamedTuple):
    columns: list[str]
    rows: list[tuple[Any, ...]]


def check_tenant(tenant_id: object) -> str:
    if not isinstance(tenant_id, str) or not _TENANT.fullmatch(tenant_id):
        raise IsolationError(f"tenant_id {tenant_id!r} is missing or not allowed")
    return tenant_id


def _literal(text: str) -> str:
    return "'" + text.replace("'", "''") + "'"


def _paths(files: Sequence[Path]) -> str:
    return "[" + ", ".join(_literal(str(f)) for f in files) + "]"


def _data_folder(root: str | Path) -> Path:
    path = Path(root).resolve(strict=True)
    # DuckDB takes every path for a pattern, so `data[12]` would look into the neighbours `data1` and `data2`
    # and name them in the error.
    if set("*?[") & set(str(path)):
        raise IsolationError(f"wildcard in the path of the data folder: {path}")
    return path


def _real_dir(path: Path) -> bool:
    if path.is_symlink():
        raise IsolationError(f"symbolic link inside the data folder: {path.name}")
    return path.is_dir()


def _segments(file: Path) -> tuple[int, int] | None:
    m = _RANGE.fullmatch(file.name)
    return (int(m[1], 16), int(m[2], 16)) if m else None


def _current(files: Iterable[Path]) -> list[Path]:
    """Without the files that a merged one has replaced. They stay on disk for a while."""
    plain, ranged = [], []
    for f in files:
        r = _segments(f)
        ranged.append((r[0], -r[1], f)) if r else plain.append(f)
    kept, top = [], -1
    for _, hi, f in sorted(ranged):
        if -hi > top:
            kept.append(f)
            top = -hi
    return sorted(plain) + kept


def _event_files(home: Path) -> list[Path]:
    # Unfinished files end in .parquet.tmp and do not match.
    return _current(f for f in (home / EVENTS).iterdir() if _BATCH.fullmatch(f.name)) if _real_dir(home / EVENTS) else []


def _record_files(folder: Path) -> list[Path]:
    """The files that count. A compacted file replaces every other one up to its sequence number."""
    named = [(m[1], int(m[2]), f) for f in folder.iterdir() if (m := _RECORDS.fullmatch(f.name))]
    base = max((seq for kind, seq, _ in named if kind == "c"), default=-1)
    return sorted(f for kind, seq, f in named if seq > base or (seq == base and kind == "c"))


def _records_view(files: Sequence[Path]) -> str:
    """The last version of each record, without deleted ones. Compacted rows are unique already, so only those
    with a newer change are sorted out again."""
    def read(some: Sequence[Path]) -> str:
        return f"SELECT * FROM read_parquet({_paths(some)}, hive_partitioning = false)"

    base = [f for f in files if f.name.startswith("c-")]
    changes = [f for f in files if f not in base]
    if not changes:
        return f"SELECT * EXCLUDE (seq, deleted) FROM ({read(base)})"
    newest = "QUALIFY row_number() OVER (PARTITION BY record_id ORDER BY seq DESC) = 1"
    if not base:
        return f"SELECT * EXCLUDE (seq, deleted) FROM (FROM ({read(changes)}) {newest}) WHERE NOT deleted"
    changed = f"(SELECT record_id FROM read_parquet({_paths(changes)}, hive_partitioning = false))"
    return (f"SELECT * EXCLUDE (seq, deleted) FROM ({read(base)}) WHERE record_id NOT IN {changed} UNION ALL "
            f"SELECT * EXCLUDE (seq, deleted) FROM (FROM ({read(changes)} UNION ALL "
            f"{read(base)} WHERE record_id IN {changed}) {newest}) WHERE NOT deleted")


def _files(root: Path, tenant: str) -> dict[str, list[Path]]:
    """The tenant's current files by table: event files, keyed records and the newest snapshot."""
    home = root / tenant
    if not _real_dir(home):
        raise UnknownTenant(f"no data for tenant {tenant!r}")
    found: dict[str, list[Path]] = {EVENTS: _event_files(home)}
    if _real_dir(home / RECORDS):
        found[RECORDS] = _record_files(home / RECORDS)
    snapshots = [d for d in home.iterdir() if _SNAPSHOT.fullmatch(d.name) and _real_dir(d)]
    if snapshots:
        newest = max(snapshots, key=lambda d: int(d.name))
        for table in SNAPSHOT_TABLES:
            file = newest / f"{table}.parquet"
            if file.is_symlink() or file.exists():
                found[table] = [file]
    for f in (f for files in found.values() for f in files):
        if f.is_symlink() or not f.is_file():
            if not f.is_symlink() and not f.exists():
                raise _Vanished  # Erased since we listed it.
            raise IsolationError(f"{f.name} is not a regular file")
    return {table: files for table, files in found.items() if files}


def _refuse_foreign_rows(con: duckdb.DuckDBPyConnection, tenant: str, files: Sequence[Path]) -> None:
    """Minimum and maximum from the file footers prove most files; the rest is read."""
    proven = {name for name, in con.execute(
        "SELECT file_name FROM parquet_metadata($1) WHERE path_in_schema = 'tenant_id' GROUP BY 1 "
        "HAVING bool_and(coalesce(stats_min_value = $2 AND stats_max_value = $2 AND stats_null_count = 0, false))",
        [[str(f) for f in files], tenant]).fetchall()}
    for f in files:
        if str(f) in proven:
            continue
        foreign = con.execute("SELECT count(*) FROM read_parquet($1, hive_partitioning = false) "
                              "WHERE tenant_id IS DISTINCT FROM $2", [str(f), tenant]).fetchone()[0]
        if foreign:
            raise IsolationError(f"{f.name} in the folder of tenant {tenant!r} holds {foreign} foreign rows")


class _Vanished(Exception):
    """A file or log segment was replaced while we were reading it."""


class _Instance:
    """One locked DuckDB with a fixed set of files plus a table for rows that arrived later."""

    def __init__(self, root: Path, tenant: str, tail: Tail, threads: int | None, memory_limit: str | None,
                 cache_rows: int) -> None:
        self.tenant = tenant
        # The log first, the files second: a segment leaves the log only after its file is in place, so rows can
        # turn up twice here but never be missing. `covered` removes the duplicates.
        tail.advance()
        self.epoch, self.seen, frames = tail.all(tenant)
        try:
            files = _files(root, tenant)
        except UnknownTenant:
            if not frames:
                raise
            files = {}
        erased = max((f.segment.nr for f in frames if f.kind == ERASE), default=0)
        if erased:
            last = max(i for i, f in enumerate(frames) if f.kind == ERASE)
            frames = frames[last + 1:]
            files[EVENTS] = [f for f in files.get(EVENTS, []) if (_segments(f) or (0, 0))[0] >= erased]
        files = {table: fs for table, fs in files.items() if fs}
        self.files = files
        self.covered = max((r[1] for f in files.get(EVENTS, []) if (r := _segments(f))), default=0)
        self.rows_by_segment: dict[int, int] = {}
        self.live = tail.active
        if self.live:
            import pyarrow  # noqa: F401 - now, not while a query waits for the first new batch
        self.cached = False
        self.tables = tuple(files) + ((EVENTS,) if self.live and EVENTS not in files else ())
        self.con = con = duckdb.connect(":memory:")
        try:
            # GLOBAL: a plain SET would not reach the cursors that run the queries.
            if threads is not None:
                con.execute(f"SET GLOBAL threads = {int(threads)}")
            if memory_limit is not None:
                con.execute(f"SET GLOBAL memory_limit = {_literal(memory_limit)}")
            con.execute("SET GLOBAL autoinstall_known_extensions = false")
            con.execute("SET GLOBAL autoload_known_extensions = false")
            # Otherwise "FROM x" reads a variable x of the calling Python code.
            con.execute("SET GLOBAL python_enable_replacements = false")
            # No spilling: tenant data must not end up in a shared folder.
            con.execute("SET GLOBAL temp_directory = ''")
            # Files never change under their name, so their footers can stay in memory.
            con.execute("SET GLOBAL parquet_metadata_cache = true")
            everything = [f for fs in files.values() for f in fs]
            con.execute(f"SET GLOBAL allowed_paths = {_paths(everything)}")
            con.execute("SET GLOBAL enable_external_access = false")
            con.execute("SET GLOBAL lock_configuration = true")
            if everything:
                _refuse_foreign_rows(con, tenant, everything)
            for table, fs in files.items():
                # hive_partitioning would let a folder called tenant_id=x override the column.
                rows = (_records_view(fs) if table == RECORDS else
                        f"SELECT * FROM read_parquet({_paths(fs)}, hive_partitioning = false)")
                select = f"SELECT * FROM ({rows}) WHERE tenant_id = {_literal(tenant)}"
                if table == EVENTS and self._rows(fs, cache_rows) <= cache_rows:
                    # In this tenant's own DuckDB, after the check above, and through the same filter as the view.
                    try:
                        con.execute(f"CREATE TABLE _warm AS {select} ORDER BY ts_ms")
                        select, self.cached = "SELECT * FROM _warm", True
                    except duckdb.OutOfMemoryException:
                        pass  # `memory_limit` is too small for them. The files still work.
                if table == EVENTS and self.live:
                    select += " UNION ALL BY NAME SELECT * FROM _hot"
                    self._create_hot()
                con.execute(f"CREATE VIEW {table} AS {select}")
            if self.live and EVENTS not in files:
                self._create_hot()
                con.execute(f"CREATE VIEW {EVENTS} AS SELECT * FROM _hot")
            self.writer = con.cursor()
            self.add(frames)
        except BaseException as e:
            con.close()
            if isinstance(e, duckdb.Error) and self.gone():
                raise _Vanished from None
            raise

    def _rows(self, files: Sequence[Path], budget: int) -> float:
        if budget <= 0:
            return float("inf")
        return self.con.execute("SELECT sum(num_rows) FROM parquet_file_metadata($1)",
                                [[str(f) for f in files]]).fetchone()[0]

    def _create_hot(self) -> None:
        columns = ", ".join(f"{c} {t}" for c, t in _HOT_COLUMNS.items())
        self.con.execute(f"CREATE TABLE _hot ({columns})")

    def add(self, frames: list) -> None:
        frames = [f for f in frames if f.segment.nr > self.covered]
        if not frames:
            return
        import pyarrow as pa
        try:
            batches = [f.read(self.tenant) for f in frames]
            if any(b is None for b in batches):
                raise _Vanished
            new = pa.Table.from_batches(batches)
            # Offsets that point outside their buffer would otherwise crash the process, not raise.
            new.validate(full=True)
            if len(set(new.column_names)) != new.num_columns:
                raise pa.ArrowInvalid("a column appears twice")
        except (pa.ArrowException, UnicodeDecodeError) as e:
            raise OSError(f"a batch in the log is damaged: {e}") from None
        if unknown := set(new.column_names) - set(_HOT_COLUMNS):
            raise IsolationError(f"unknown columns in the log: {sorted(unknown)}")
        # Straight into the table: parsing and planning an INSERT would take longer than copying the rows.
        new = pa.table({c: pa.repeat(pa.scalar(self.tenant), new.num_rows) if c == "tenant_id"
                        else new[c] if c in new.column_names else pa.nulls(new.num_rows) for c in _HOT_COLUMNS})
        self.writer.from_arrow(new).insert_into("_hot")
        for f, b in zip(frames, batches):
            self.rows_by_segment[f.segment.nr] = self.rows_by_segment.get(f.segment.nr, 0) + b.num_rows

    def gone(self) -> bool:
        return not all(f.exists() for fs in self.files.values() for f in fs)

    def outdated(self, home: Path) -> str | None:
        """"now": files we do not know from the log. "soon": files about to be deleted, or much memory to free."""
        ours, there = self.files.get(EVENTS, []), _event_files(home)
        if any(_segments(f) is None for f in set(there) - set(ours)):
            return "now"
        top = max((r[1] for f in there if (r := _segments(f))), default=0)
        flushed = sum(n for nr, n in self.rows_by_segment.items() if nr <= top)
        return "soon" if set(ours) - set(there) or flushed > _MAX_FLUSHED else None


class TenantScope:
    """All data of one tenant. Keep it open: opening starts a DuckDB, querying does not.

    `query` may be called from several threads at once, and each call is held to `limits`. `records` and snapshot tables
    such as `lessons` are read when the scope opens and whenever it rebuilds itself; call `rebuild` to see their new rows
    at once.

    `cache_rows`: hold the usage events unpacked in memory if there are at most this many, about 100 bytes each.
    Opening and rebuilding then read them all. Off by default. `cached` tells whether it applies. They count towards
    `memory_limit`; if they do not fit into it, the files are read as usual.
    """

    def __init__(self, root: str | Path, tenant_id: str, *, threads: int | None = None,
                 memory_limit: str | None = MEMORY_LIMIT, cache_rows: int = 0, limits: Limits = Limits(),
                 tail: Tail | None = None) -> None:
        self.tenant_id = check_tenant(tenant_id)
        self._root = _data_folder(root)
        self._events = self._root / self.tenant_id / EVENTS
        self._resources, self.limits = (threads, memory_limit, cache_rows), limits
        self._tail = tail or Tail(self._root)
        self._lock = threading.Lock()  # Around everything that changes `_now`.
        self._local = threading.local()
        self._checked: OrderedDict[str, None] = OrderedDict()
        self._stamp = self._folder_stamp()
        self._now = self._build()

    @property
    def tables(self) -> tuple[str, ...]:
        return self._now.tables

    @property
    def cached(self) -> bool:
        return self._now.cached

    def _folder_stamp(self) -> int:
        try:
            return self._events.stat().st_mtime_ns
        except OSError:
            return 0

    def _build(self) -> _Instance:
        for attempt in range(_TRIES):
            try:
                return _Instance(self._root, self.tenant_id, self._tail, *self._resources)
            except _Vanished:
                time.sleep(attempt / 1000)  # Whoever deletes needs a moment to finish.
        raise IsolationError("the data folder changes faster than it can be read")

    def _catch_up(self, now: _Instance) -> bool:
        """Add the batches confirmed since. False: `now` cannot follow any more."""
        if now.live != self._tail.active:
            return False
        epoch, count, frames = self._tail.since(self.tenant_id, now.seen)
        if epoch != now.epoch or frames is None or any(f.kind == ERASE for f in frames):
            return False
        try:
            now.add(frames)
        except _Vanished:
            return False
        now.seen = count  # Last: other threads skip the lock once they see it.
        return True

    def refresh(self) -> None:
        """Make every confirmed batch visible. `query` does this itself."""
        self._tail.advance()
        now, stamp = self._now, self._folder_stamp()
        if stamp != self._stamp:
            with self._lock:
                if stamp != self._stamp:
                    if self._now.outdated(self._events.parent) == "now":
                        self._now = self._build()
                    self._stamp = stamp
            now = self._now
        tail = self._tail
        if now.epoch == tail.epoch and now.seen == tail.count(self.tenant_id) and now.live == tail.active:
            return
        with self._lock:
            if not self._catch_up(self._now):
                self._now = self._build()

    def rebuild(self) -> None:
        """Switch to the current files. Queries go on with the old ones until the switch."""
        fresh = self._build()
        with self._lock:
            # What arrived during the build is added here, so nothing disappears again.
            self._now = fresh if self._catch_up(fresh) else self._build()

    def maintain(self) -> None:
        """Rebuild before our files are deleted. A pool calls this in the background."""
        self.refresh()
        if self._now.outdated(self._events.parent):
            self.rebuild()

    def _cursor(self, now: _Instance) -> duckdb.DuckDBPyConnection:
        if getattr(self._local, "of", None) is not now:
            self._local.of, self._local.cursor = now, now.con.cursor()
        return self._local.cursor

    def _check(self, cur: duckdb.DuckDBPyConnection, sql: str) -> None:
        """The result depends on the text alone, so it is remembered."""
        if sql in self._checked:
            return
        check_sql(cur, sql, self.limits)
        self._checked[sql] = None
        if len(self._checked) > 256:
            self._checked.popitem(last=False)

    def _run(self, cur: duckdb.DuckDBPyConnection, sql: str, params: Sequence[Any] | dict[str, Any]) -> Result:
        with watchdog.limit(cur, self.limits.seconds):
            self._check(cur, sql)
            # DuckDB itself refuses to change tables here, whatever `check_sql` may have missed.
            cur.execute("BEGIN TRANSACTION READ ONLY")
            try:
                cur.execute(sql, params)
                return Result([c[0] for c in cur.description], fetch(cur, self.limits))
            finally:
                cur.execute("ROLLBACK")

    def query(self, sql: str, params: Sequence[Any] | dict[str, Any] = ()) -> Result:
        """Run one SELECT. Pass values as `params`; never build SQL from them."""
        for attempt in range(_TRIES):
            self.refresh()
            now = self._now
            cur = self._cursor(now)
            try:
                return self._run(cur, sql, params)
            except duckdb.Error:
                # Only if a merge has removed our files; any other error belongs to the query.
                if attempt == _TRIES - 1 or not now.gone():
                    raise
                with self._lock:
                    if self._now is now:
                        self._now = self._build()
        raise AssertionError("unreachable")

    def close(self) -> None:
        self._local = threading.local()
        self._now.con.close()

    def __enter__(self) -> TenantScope:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class ScopePool:
    """Open scopes for many tenants, kept current by one thread in the background."""

    def __init__(self, root: str | Path, *, max_scopes: int = 64, threads: int | None = 1,
                 memory_limit: str | None = MEMORY_LIMIT, cache_rows: int = 0, limits: Limits = Limits(),
                 interval: float = 0.25) -> None:
        self._root, self._max = _data_folder(root), max_scopes
        self._options = {"threads": threads, "memory_limit": memory_limit, "cache_rows": cache_rows, "limits": limits}
        self._tail = Tail(self._root)
        self._scopes: OrderedDict[str, TenantScope] = OrderedDict()
        self._lock, self._stop = threading.Lock(), threading.Event()
        self._thread = threading.Thread(target=self._run, args=(interval,), daemon=True, name="ocdb-scopes")
        self._thread.start()

    def scope(self, tenant_id: str) -> TenantScope:
        """The open scope of this tenant. Do not close it; the pool does."""
        check_tenant(tenant_id)
        with self._lock:
            found = self._scopes.get(tenant_id)
            if found:
                self._scopes.move_to_end(tenant_id)
                return found
        new = TenantScope(self._root, tenant_id, tail=self._tail, **self._options)
        with self._lock:
            found = self._scopes.setdefault(tenant_id, new)
            self._scopes.move_to_end(tenant_id)
            if len(self._scopes) > self._max:
                # Not closed here: a caller may still hold it. It goes away with the last reference.
                self._scopes.popitem(last=False)
        return found

    def _run(self, interval: float) -> None:
        while not self._stop.wait(interval):
            with self._lock:
                scopes = list(self._scopes.items())
            for tenant, s in scopes:
                if self._stop.is_set():
                    return
                try:
                    s.maintain()
                except Exception:  # noqa: BLE001 - the next query opens a new scope and reports the reason
                    with self._lock:
                        if self._scopes.get(tenant) is s:
                            del self._scopes[tenant]

    def close(self) -> None:
        self._stop.set()
        self._thread.join()
        with self._lock:
            for s in self._scopes.values():
                s.close()
            self._scopes.clear()

    def __enter__(self) -> ScopePool:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
