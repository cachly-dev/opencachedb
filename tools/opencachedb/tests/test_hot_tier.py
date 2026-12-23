"""Confirmed batches are visible at once, exactly once, and only to their tenant, while files come and go."""

from __future__ import annotations

import os
import subprocess
import threading
import time
from pathlib import Path

import duckdb
import pyarrow.parquet as pq
import pytest
from logwriter import LogWriter, rows

from opencachedb import scope
from opencachedb.scope import EVENTS, IsolationError, ScopePool, TenantScope, UnknownTenant

A, B = "team-a", "team-b"
pytestmark = pytest.mark.usefixtures("mode")
LOADER = Path(__file__).resolve().parents[3] / "cortex-rs/target/release/examples/ocdb-load"
COUNT = "SELECT count(*) FROM usage_events"


def count(s: TenantScope) -> int:
    return s.query(COUNT).rows[0][0]


@pytest.fixture(params=[3, 2, 1], ids=["columnar", "arrow", "arrow-crc32"])
def log(tmp_path: Path, request: pytest.FixtureRequest) -> LogWriter:
    return LogWriter(tmp_path / "data", request.param)


def test_new_batches_appear_without_a_new_duckdb(log: LogWriter) -> None:
    log.add(A, rows("first"))
    with TenantScope(log.root, A) as s:
        instance = s._now
        assert count(s) == 100
        for i in range(2, 6):
            log.add(B, rows("other"))
            log.add(A, rows("more"))
            assert count(s) == i * 100
        assert s._now is instance
        assert s.query("SELECT DISTINCT tenant_id, event, hit FROM usage_events").rows == [(A, "query", None)]


def test_unconfirmed_batches_stay_invisible(log: LogWriter) -> None:
    log.add(A, rows("x"))
    with TenantScope(log.root, A) as s:
        log.add(A, rows("not synced yet"), confirm=False)
        assert count(s) == 100
        log.confirm()
        assert count(s) == 200


def test_a_scope_that_started_without_a_log_finds_it_later(tmp_path: Path) -> None:
    root = tmp_path / "data"
    (root / A).mkdir(parents=True)
    with TenantScope(root, A) as s:
        assert s.tables == ()
        LogWriter(root).add(A, rows("x"))
        assert count(s) == 100


def test_a_reader_may_look_between_two_segments(log: LogWriter) -> None:
    """The writer confirms the end of a segment first and the next segment a moment later."""
    log.add(A, rows("one"))
    with TenantScope(log.root, A) as s:
        now = s._now
        log.write(log.frame("", b"", 0, 3))
        assert s.query(COUNT).rows == [(100,)]
        log.begin()
        log.add(A, rows("two"))
        assert s.query(COUNT).rows == [(200,)]
        assert s._now is now, "started over for nothing"


def test_a_segment_that_became_a_file_counts_once(log: LogWriter) -> None:
    log.add(A, rows("one"))
    with TenantScope(log.root, A) as old:
        assert count(old) == 100
        nr = log.rotate()
        log.file(A, nr, nr, [rows("one")])
        with TenantScope(log.root, A) as fresh:  # File and segment are both there.
            assert (count(old), count(fresh)) == (100, 100)
            log.path(nr).unlink()
            log.add(A, rows("two"))
            assert (count(old), count(fresh)) == (200, 200)
    with TenantScope(log.root, A) as s:
        assert count(s) == 200


def test_a_merged_file_replaces_its_parts(log: LogWriter) -> None:
    parts = [log.file(A, i, i, [rows(f"part {i}")]) for i in (1, 2, 3)]
    log.nr = 3
    log.path(1).unlink()
    log.begin()
    with TenantScope(log.root, A) as s:
        assert count(s) == 300
        log.file(A, 1, 3, [rows(f"part {i}") for i in (1, 2, 3)])
        with TenantScope(log.root, A) as fresh:
            assert (count(fresh), len(fresh._now.files[EVENTS])) == (300, 1)
        for p in parts:
            p.unlink()
        # The files of this scope are gone in the middle of its life.
        assert count(s) == 300


@pytest.mark.parametrize("reuse", [False, True])
def test_a_reader_that_slept_through_several_segments_starts_over(log: LogWriter, reuse: bool) -> None:
    log.add(A, rows("0"))
    with TenantScope(log.root, A) as s:
        assert count(s) == 100
        for i in range(1, 5):
            nr = log.rotate()
            log.file(A, nr, nr, [rows(str(i))])
            spare = log.path(nr).rename(log.dir / "x.spare")
            if reuse:  # Old frames stay behind the new end.
                log.nr -= 1
                log.path(log.nr + 1).unlink()
                log.begin(spare)
            log.add(A, rows(str(i)))
        assert count(s) == 500


def test_erase_takes_effect_in_open_scopes(log: LogWriter) -> None:
    log.file(A, 1, 1, [rows("in a file")])
    log.rotate()
    log.add(A, rows("in the log"))
    log.add(B, rows("neighbour"))
    with TenantScope(log.root, A) as a, TenantScope(log.root, B) as b:
        assert (count(a), count(b)) == (200, 100)
        log.erase(A)
        assert (count(a), count(b)) == (0, 100)
        log.add(A, rows("later"))
        assert a.query("SELECT DISTINCT query_hash FROM usage_events").rows == [("later",)]
        with TenantScope(log.root, A) as fresh:
            assert count(fresh) == 100


def test_files_erased_while_a_scope_opens_are_not_an_error(log: LogWriter, monkeypatch: pytest.MonkeyPatch) -> None:
    log.file(A, 1, 1, [rows("x")])
    listed, calls = scope._event_files, []

    def list_then_lose_one(home: Path) -> list[Path]:
        calls.append(home)
        gone = [home / EVENTS / f"s{9:016x}-{9:016x}.parquet"] if len(calls) < 4 else []
        return listed(home) + gone

    monkeypatch.setattr(scope, "_event_files", list_then_lose_one)
    with TenantScope(log.root, A) as s:
        assert count(s) == 100
    assert len(calls) >= 4


def test_a_reader_that_starts_over_still_knows_there_is_a_log(log: LogWriter) -> None:
    """Other threads look at `active` meanwhile; without it they would open an instance without the hot table."""
    log.add(A, rows("x"))
    with TenantScope(log.root, A) as s:
        s._tail._restart()
        assert s._tail.active


def test_a_tenant_known_only_from_the_log(log: LogWriter) -> None:
    log.add(A, rows("x"))
    with TenantScope(log.root, A) as s:
        assert count(s) == 100
    with pytest.raises(UnknownTenant):
        TenantScope(log.root, B)


def test_damaged_frames_are_never_returned(log: LogWriter) -> None:
    log.add(A, rows("good"))
    start = log.pos
    log.add(A, rows("bad"))
    with open(log.path(log.nr), "r+b") as f:
        f.seek(start + 400)
        f.write(b"\xff" * 8)
    with pytest.raises(IsolationError, match="changes faster"):
        TenantScope(log.root, A)


def test_a_frame_whose_header_lies_about_the_tenant(log: LogWriter) -> None:
    """B's rows under A's name in the header, checksums intact except for the name inside the body."""
    with TenantScope(log.root, A) if (log.root / A).mkdir() is None else None as s:
        log.add(B, rows("CANARY-OF-B"))
        s.refresh()
        frame = s._tail._frames[B][0]
        with pytest.raises(PermissionError):
            frame.read(A)
        with pytest.raises(PermissionError):
            frame._replace(tenant=A).read(A)


@pytest.mark.parametrize("what", [".wal", "durable", "segment"])
def test_symlinks_in_the_log_are_refused(log: LogWriter, tmp_path: Path, what: str) -> None:
    log.add(A, rows("x"))
    victim = {".wal": log.dir, "durable": log.dir / "durable", "segment": log.path(1)}[what]
    os.symlink(victim.rename(tmp_path / "elsewhere"), victim)
    with pytest.raises(OSError):
        TenantScope(log.root, A)


def test_registered_batches_are_not_visible_to_queries(log: LogWriter) -> None:
    log.add(A, rows("x"))
    with TenantScope(log.root, A) as s:
        s._now.writer.register("_new", pq.read_table(log.file(B, 9, 9, [rows("CANARY-OF-B")])))
        with pytest.raises(duckdb.CatalogException):
            s.query("SELECT * FROM _new")


def test_pool_keeps_scopes_and_limits_their_number(log: LogWriter) -> None:
    for t in (A, B, "team-c"):
        log.add(t, rows(t))
    with ScopePool(log.root, max_scopes=2) as pool:
        a = pool.scope(A)
        assert pool.scope(A) is a
        pool.scope(B), pool.scope("team-c")
        assert len(pool._scopes) == 2
        assert count(a) == 100  # Pushed out, but still usable by whoever holds it.
        assert pool.scope(A) is not a
        with pytest.raises(IsolationError):
            pool.scope("../team-b")


def test_pool_moves_to_new_files_in_the_background(log: LogWriter) -> None:
    log.add(A, rows("x"))
    with ScopePool(log.root, interval=0.02) as pool:
        s = pool.scope(A)
        old = s._now
        nr = log.rotate()
        part = log.file(A, nr, nr, [rows("x")])
        s.rebuild()
        assert s._now is not old and s._now.files[EVENTS] == [part]
        merged = log.file(A, nr, nr + 1, [rows("x")])
        deadline = time.monotonic() + 5
        while s._now.files[EVENTS] != [merged] and time.monotonic() < deadline:
            time.sleep(0.01)
        assert s._now.files[EVENTS] == [merged]


@pytest.mark.skipif(not LOADER.exists(), reason="cargo build --release -p opencachedb-ingest --example ocdb-load")
def test_with_the_real_engine(tmp_path: Path) -> None:
    """Rust writes, flushes and merges; Python reads all the time. Counts only grow, by whole batches."""
    source, root, batches, tenants = tmp_path / "s.parquet", tmp_path / "data", 900, ("t0", "t1", "t2")
    with duckdb.connect() as con:
        con.execute(f"""COPY (SELECT 't' || (i // 100 % 3) AS tenant_id, i::BIGINT AS ts_ms, 'query' AS event,
            i::VARCHAR AS query_hash, true AS hit, 1::UBIGINT AS latency_us, 1::UBIGINT AS cost_tokens,
            1::UBIGINT AS lesson_row_id, 1::UBIGINT AS injected_tokens, 1::UBIGINT AS prevented_tokens,
            true AS prevented_error FROM range({batches * 100}) t(i)) TO '{source}' (FORMAT parquet)""")
    for t in tenants:
        (root / t).mkdir(parents=True)
    writer = subprocess.Popen([LOADER, root, source, "100", "4", "rows", "75"], stdout=subprocess.DEVNULL)
    errors, seen = [], {t: 0 for t in tenants}
    with ScopePool(root) as pool:
        def read(t: str) -> None:
            try:
                while writer.poll() is None:
                    n, distinct, foreign = pool.scope(t).query(
                        "SELECT count(*), count(DISTINCT ts_ms), count(*) FILTER (ts_ms // 100 % 3 <> ?) "
                        "FROM usage_events", [int(t[1])]).rows[0] if pool.scope(t).tables else (0, 0, 0)
                    assert n == distinct and foreign == 0 and n % 100 == 0 and n >= seen[t]
                    seen[t] = n
            except BaseException as e:  # noqa: BLE001 - reported below
                errors.append(e)
        threads = [threading.Thread(target=read, args=(t,)) for t in tenants]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert writer.wait() == 0
        assert not errors
        for t in tenants:
            assert count(pool.scope(t)) == batches * 100 // 3
