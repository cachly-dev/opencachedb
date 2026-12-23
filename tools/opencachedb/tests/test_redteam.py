"""Attacks found in the audit of December 2026 (docs/internal/opencachedb-security-audit-2026-12.md)."""

from __future__ import annotations

import json
import os
import shutil
import threading
import time
from pathlib import Path

import duckdb
import pytest
from logwriter import LogWriter, rows

from opencachedb import cli, db, demo, manifest
from opencachedb.guard import exact
from opencachedb.scope import EVENTS, IsolationError, LimitExceeded, Limits, ScopePool, TenantScope

pytestmark = pytest.mark.usefixtures("mode")
A, B = "team-a", "team-b"
COUNT = "SELECT count(*), count(DISTINCT tenant_id) FROM usage_events"
IN_CTE = tuple(int(x) for x in duckdb.__version__.split(".")[:2]) >= (2, 0)  # DuckDB can write inside WITH.


@pytest.fixture
def log(tmp_path: Path) -> LogWriter:
    log = LogWriter(tmp_path / "data")
    log.file(A, 1, 1, [rows("own")])
    log.rotate()
    log.add(A, rows("hot"))
    log.add(B, rows("CANARY-OF-B"))
    return log


def quoted(sql: str) -> str:
    return sql.replace("'", "''")


COPY = "WITH x AS (COPY (SELECT 'team-b' AS tenant_id) TO '{f}' (FORMAT parquet, USE_TMP_FILE false)) SELECT * FROM x"
WRITES = {
    "overwrite own file": COPY,
    "overwrite from a plan": f"SELECT * FROM json_execute_serialized_sql(json_serialize_sql('{quoted(COPY)}'))",
    "overwrite from a plan in a string": "SELECT * FROM query('" + quoted(
        f"SELECT * FROM json_execute_serialized_sql(json_serialize_sql('{quoted(COPY)}'))") + "')",
    "describe": f"DESCRIBE {COPY}",
    "lower WITH": f"SELECT * FROM (WITH y AS ({COPY}) SELECT * FROM y)",
    "forge rows": "WITH x AS (INSERT INTO _hot (tenant_id) VALUES ('team-b') RETURNING *) SELECT * FROM x",
    "delete rows": "WITH x AS (DELETE FROM _hot RETURNING *) SELECT * FROM x",
    "change rows": "WITH x AS (UPDATE _hot SET tenant_id = 'team-b' RETURNING *) SELECT * FROM x",
    "forge from a string": "SELECT * FROM query('WITH x AS (DELETE FROM _hot RETURNING *) SELECT * FROM x')",
    "test data": "SELECT * FROM dbgen(sf = 0)",
}


@pytest.mark.parametrize("name", WRITES)
def test_a_select_cannot_write(log: LogWriter, name: str) -> None:
    file = next((log.root / A / EVENTS).iterdir())
    before = file.read_bytes()
    with TenantScope(log.root, A) as s:
        tables = s.query("SHOW TABLES").rows
        with pytest.raises((IsolationError, duckdb.Error)):
            s.query(WRITES[name].format(f=file))
        assert file.read_bytes() == before
        assert s.query("SHOW TABLES").rows == tables
        assert s.query(COUNT).rows == [(200, 1)]


@pytest.mark.skipif(not IN_CTE, reason="only DuckDB 2 can write inside WITH")
def test_the_overwrite_attack_works_without_the_check(log: LogWriter) -> None:
    """Otherwise the test above proves nothing."""
    file = next((log.root / A / EVENTS).iterdir())
    before = file.read_bytes()
    with TenantScope(log.root, A) as s:
        s._now.con.execute(COPY.format(f=file))
    assert file.read_bytes() != before


@pytest.mark.parametrize("name", ["forge rows", "delete rows", "change rows", "test data"])
def test_the_transaction_alone_stops_changes(log: LogWriter, monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    monkeypatch.setattr("opencachedb.scope.check_sql", lambda *_: None)
    with TenantScope(log.root, A) as s:
        with pytest.raises(duckdb.Error):
            s.query(WRITES[name])
        assert s.query(COUNT).rows == [(200, 1)]


@pytest.mark.parametrize("sql", [
    "WITH a AS MATERIALIZED (SELECT 1 AS x), b AS (SELECT * FROM a) SELECT * FROM b",
    "WITH RECURSIVE t(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM t WHERE x < 1) SELECT * FROM t",
    "SELECT 1 EXCEPT SELECT 2", "VALUES (1)", "FROM range(1, 2)",
    "SELECT 1 WHERE '\"type\":\"COPY_QUERY_NODE\"' <> 'INSERT INTO query(1)'",
])
def test_reading_queries_still_work(log: LogWriter, sql: str) -> None:
    with TenantScope(log.root, A) as s:
        assert s.query(sql).rows == [(1,)]


@pytest.mark.parametrize("sql", [
    "SELECT count(*) FROM range(1000000000000) a, range(1000) b WHERE (a.range * b.range) % 7 = 3",
    "WITH RECURSIVE t(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM t) SELECT max(n) FROM t",
    "SELECT * FROM range(1000000000000)",  # Endless rows instead of an endless computation.
])
def test_endless_queries_are_stopped(log: LogWriter, sql: str) -> None:
    with TenantScope(log.root, A, threads=1, limits=Limits(seconds=0.3, rows=10**12, result_bytes=10**12)) as s:
        start = time.monotonic()
        with pytest.raises(LimitExceeded, match="longer than 0.3 s"):
            s.query(sql)
        assert time.monotonic() - start < 5
        assert s.query(COUNT).rows == [(200, 1)], "the scope must stay usable"


def test_a_time_limit_hits_only_its_own_query(log: LogWriter) -> None:
    ok: list[object] = []
    with TenantScope(log.root, A, threads=1) as fast, \
            TenantScope(log.root, A, threads=1, limits=Limits(seconds=0.2)) as slow:
        stop = threading.Event()

        def reader() -> None:
            while not stop.is_set():
                ok.append(fast.query(COUNT).rows)
        t = threading.Thread(target=reader)
        t.start()
        try:
            for _ in range(3):
                with pytest.raises(LimitExceeded):
                    slow.query("SELECT count(*) FROM range(1000000000000)  a, range(9) b WHERE a.range % 7 = b.range")
        finally:
            stop.set()
            t.join()
    assert ok and all(r == [(200, 1)] for r in ok)


@pytest.mark.parametrize("sql, message", [
    ("SELECT * FROM range(1001)", "more than 1000 rows"),
    ("SELECT repeat('x', 100000) FROM range(50)", "larger than"),
    ("SELECT range(1000000)", "larger than"),
    ("SELECT {'a': [repeat('x', 2000000)]}", "larger than"),
])
def test_large_results_are_refused(log: LogWriter, sql: str, message: str) -> None:
    with TenantScope(log.root, A, limits=Limits(rows=1000, result_bytes=1 << 20)) as s:
        with pytest.raises(LimitExceeded, match=message):
            s.query(sql)
        assert len(s.query("SELECT * FROM range(1000)").rows) == 1000


def test_long_queries_are_refused_before_planning(log: LogWriter) -> None:
    with TenantScope(log.root, A) as s:
        start = time.monotonic()
        with pytest.raises(LimitExceeded, match="65536 characters"):
            s.query(" UNION ALL ".join(["SELECT 1"] * 20_000))
        assert time.monotonic() - start < 1
        text = "x" * 100_000  # As a value it is fine.
        assert s.query("SELECT count(*) FROM usage_events WHERE query_hash = ?", [text]).rows == [(0,)]


def test_memory_is_limited_by_default(log: LogWriter) -> None:
    with ScopePool(log.root) as pool, TenantScope(log.root, A) as s:
        for scope in (pool.scope(A), s):
            assert scope.query("SELECT current_setting('memory_limit')").rows == [("953.6 MiB",)]
            with pytest.raises(duckdb.OutOfMemoryException):
                scope.query("SELECT list(a.range) FROM range(300000000) a")


@pytest.mark.parametrize("name", ["backup.wal", "+0000000000000001.wal", "0x00000000000001.wal", "1.wal"])
def test_stray_files_in_the_log_do_not_stop_readers(log: LogWriter, name: str) -> None:
    (log.dir / name).write_bytes(b"junk")
    with TenantScope(log.root, A) as s:
        assert s.query(COUNT).rows == [(200, 1)]


@pytest.mark.parametrize("name", ["d[ab]", "d*", "d?"])
def test_wildcards_in_the_data_folder_are_refused(tmp_path: Path, name: str) -> None:
    """DuckDB would look into the neighbours and name their files in the error."""
    for folder, marker in ((name, "own"), ("da", "neighbour")):
        LogWriter(tmp_path / folder).file(A, 1, 1, [rows(marker)])
    for kind in (lambda root: TenantScope(root, A), ScopePool):
        with pytest.raises(IsolationError, match="wildcard"):
            kind(tmp_path / name)


def test_a_snapshot_folder_with_wildcards_reads_only_itself(snapshot: Path, tmp_path: Path) -> None:
    root = shutil.copytree(snapshot, tmp_path / "s[ab]")
    shutil.copytree(snapshot, tmp_path / "sa")
    demo_rows = manifest.load(root).files["lessons"]["rows"]
    manifest.verify(root)
    assert db.load(root)[0].execute("SELECT count(*) FROM lessons").fetchone() == (demo_rows,)


def test_exact_escapes_every_wildcard() -> None:
    assert exact("/a*b?c[1]") == "/a[*]b[?]c[[]1]"


# ---------------------------------------------------------------- snapshots and CLI


@pytest.fixture
def snapshot(tmp_path: Path) -> Path:
    demo.write_snapshot(tmp_path / "s", demo.demo_rows(1))
    return tmp_path / "s"


def claim(root: Path, tenant: str) -> None:
    path = root / manifest.MANIFEST
    path.write_bytes(manifest.seal({**json.loads(path.read_text()), "tenant_id": tenant}))


def test_a_folder_name_cannot_vouch_for_foreign_rows(snapshot: Path, tmp_path: Path) -> None:
    root = shutil.copytree(snapshot, tmp_path / "tenant_id=victim" / "s")
    claim(root, "victim")
    with pytest.raises(manifest.ManifestError, match="do not belong to tenant 'victim'"):
        manifest.verify(root)
    with pytest.raises(manifest.ManifestError, match="do not belong to 'victim'"):
        db.load(root)


def test_foreign_rows_are_refused_without_verify(snapshot: Path) -> None:
    claim(snapshot, "victim")
    assert cli.main([str(snapshot)]) == 1


def test_a_linked_table_is_refused_without_verify(snapshot: Path, tmp_path: Path) -> None:
    file = snapshot / "lessons.parquet"
    os.symlink(file.rename(tmp_path / "elsewhere.parquet"), file)
    with pytest.raises(manifest.ManifestError, match="lessons.parquet is missing or not a regular file"):
        db.load(snapshot)


@pytest.mark.parametrize("content", [b"[" * 200_000, b" " * (manifest.MAX_MANIFEST_BYTES + 1), b"\xff\xfe"])
def test_hostile_manifests_are_errors(tmp_path: Path, content: bytes) -> None:
    (tmp_path / manifest.MANIFEST).write_bytes(content)
    assert cli.main([str(tmp_path)]) == 1


def test_a_pipe_as_manifest_does_not_hang(tmp_path: Path) -> None:
    os.mkfifo(tmp_path / manifest.MANIFEST)
    assert cli.main([str(tmp_path)]) == 1
