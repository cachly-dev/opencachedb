"""Arbitrary and mutated input for the SQL guard, the manifest and the log reader.

Everything must end in a result or in one of the documented errors. Any other exception, a hang or a crash of DuckDB
fails the test. More cases: `OCDB_FUZZ_CASES=20000 python -m pytest tests/test_fuzz.py`.
"""

from __future__ import annotations

import json
import os
import struct
import tempfile
from collections.abc import Iterator
from pathlib import Path
from unittest import mock

import duckdb
import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st
from logwriter import LogWriter, rows

from opencachedb import manifest
from opencachedb.crc32c import crc32c
from opencachedb.guard import Limits, check_sql
from opencachedb.scope import IsolationError, LimitExceeded, TenantScope

A, B, CANARY = "team-a", "team-b", "CANARY-OF-B"
CASES = int(os.environ.get("OCDB_FUZZ_CASES", "300"))
# DuckDB starts threads and its first queries are slow: no deadline per case.
fuzz = settings(max_examples=CASES, deadline=None, database=None, suppress_health_check=list(HealthCheck))

# Pieces that get past the parser far more often than random letters do.
PIECES = [
    "SELECT", "*", "FROM", "usage_events", "_hot", "WHERE", "tenant_id", "=", "'team-a'", "'team-b'", "WITH", "x", "AS",
    "MATERIALIZED", "RECURSIVE", "(", ")", ",", ";", "INSERT INTO _hot (tenant_id) VALUES ('team-b')", "RETURNING *",
    "DELETE FROM _hot", "UPDATE _hot SET tenant_id = 'team-b'", "DROP TABLE _hot", "CREATE TABLE y AS SELECT 1",
    "COPY (SELECT 1) TO 'x.parquet'", "query(", "'DELETE FROM _hot'", "json_execute_serialized_sql(", "dbgen(sf=0)",
    "read_parquet('**')", "glob('/*')", "read_text('/etc/passwd')", "ATTACH 'x.db'", "SET memory_limit='1GB'", "PRAGMA",
    "UNION ALL", "EXCEPT", "count(*)", "NULL", "1", "0x", "1e999", "''", '"', "'", "$1", "?", "--", "/*", "*/", "\n",
    "ORDER BY", "LIMIT 3", "PIVOT", "ON", "VALUES (1)", "DESCRIBE", "SUMMARIZE", "EXPLAIN", "CALL", "{'a': 1}", "[1]",
    "x -> x", "::", "INTERVAL", "\0", "\ud800", "\u202e", "ä", "SELECT_NODE", '"type":"SELECT_NODE"',
]
SQL = st.one_of(
    st.text(max_size=80),
    st.lists(st.sampled_from(PIECES), max_size=14).map(" ".join),
    st.lists(st.sampled_from(PIECES), max_size=10).map(lambda p: "SELECT * FROM usage_events " + " ".join(p)),
    st.lists(st.sampled_from(PIECES), max_size=6).map(lambda p: "WITH x AS (" + " ".join(p) + ") SELECT * FROM x"),
    # Bytes that are not text, as a careless caller would decode them.
    st.binary(max_size=60).map(lambda b: b.decode("utf-8", "surrogateescape")),
)
ALLOWED = (IsolationError, LimitExceeded, duckdb.Error)
LIMITS = Limits(seconds=5, rows=1000, result_bytes=1 << 20)


@pytest.fixture(scope="module")
def data() -> Iterator[tuple[LogWriter, TenantScope]]:
    with tempfile.TemporaryDirectory() as d:
        log = LogWriter(Path(d) / "data")
        log.file(A, 1, 1, [rows("own", 5)])
        log.file(B, 1, 1, [rows(CANARY, 5)])
        log.rotate()
        log.add(A, rows("hot", 5))
        log.add(B, rows(CANARY, 5))
        with TenantScope(log.root, A, threads=1, limits=LIMITS) as s:
            yield log, s


@given(sql=SQL)
@example(sql="\ud800")
@example(sql="SELECT '\ud800'")
@example(sql="\0")
@example(sql="SELECT 1\0; DROP TABLE _hot")
@fuzz
def test_any_sql_is_answered_or_refused(data: tuple[LogWriter, TenantScope], sql: str) -> None:
    log, scope = data
    before = {p: p.read_bytes() for p in log.root.rglob("*") if p.is_file()}
    try:
        found = repr(scope.query(sql))
    except ALLOWED:
        found = ""
    assert CANARY not in found
    # Nothing written, neither in memory nor on disk, whatever the statement was.
    assert scope.query("SELECT count(*), min(tenant_id), max(tenant_id) FROM usage_events").rows == [(10, A, A)]
    assert {p: p.read_bytes() for p in log.root.rglob("*") if p.is_file()} == before


@given(sql=SQL)
@fuzz
def test_the_guard_alone_never_lets_a_change_through(sql: str) -> None:
    """Without the read-only transaction and the locked configuration behind it."""
    with duckdb.connect(config={"enable_external_access": False}) as con:
        con.execute("CREATE TABLE _hot AS SELECT 'team-a' AS tenant_id")
        con.execute("CREATE VIEW usage_events AS SELECT * FROM _hot")
        state = "SELECT (SELECT list(tenant_id) FROM _hot), (SELECT list(table_name) FROM duckdb_tables())"
        before = con.execute(state).fetchone()
        try:
            check_sql(con, sql, LIMITS)
        except ALLOWED:
            return
        try:
            con.execute(sql).fetchmany(10)
        except duckdb.Error:
            pass
        assert con.execute(state).fetchone() == before


JSON = st.recursive(
    st.none() | st.booleans() | st.integers() | st.floats() | st.text(max_size=10)
    | st.sampled_from(["../x", "lessons.parquet", "lessons", "0" * 64, 10 ** 400]),
    lambda v: st.lists(v, max_size=3) | st.dictionaries(st.text(max_size=8), v, max_size=3), max_leaves=6)
ENTRY = {"table": "lessons", "path": "lessons.parquet", "rows": 1, "bytes": 1, "sha256": "0" * 64}
MANIFEST = {"format_version": 2, "tenant_id": A, "created_at_ms": 1, "files": [ENTRY]}


def _load(raw: bytes) -> manifest.Manifest | None:
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / manifest.MANIFEST).write_bytes(raw)
        try:
            m = manifest.load(Path(d))
        except manifest.ManifestError:
            return None
    assert all(e["path"] == f"{t}.parquet" and t in manifest.TABLES for t, e in m.files.items())
    return m


def test_the_manifest_used_as_a_seed_is_valid() -> None:
    assert _load(manifest.seal(MANIFEST)) is not None


@given(raw=st.binary(max_size=200) | st.text(max_size=100).map(lambda s: s.encode("utf-8", "surrogatepass")))
@example(raw=b"[" * 100_000)
@example(raw=b"9" * 5000)  # More digits than int() accepts.
@example(raw=b'{"crc32c": "')
@fuzz
def test_any_bytes_as_manifest(raw: bytes) -> None:
    assert _load(raw) is None


@given(at=st.integers(0, 10_000), flip=st.integers(1, 255))
@fuzz
def test_one_changed_byte_in_the_manifest_is_found(at: int, flip: int) -> None:
    raw = bytearray(manifest.seal(MANIFEST))
    raw[at % len(raw)] ^= flip
    assert _load(bytes(raw)) is None


@given(top=st.dictionaries(st.sampled_from([*MANIFEST, "x"]), JSON, max_size=3),
       entry=st.dictionaries(st.sampled_from(list(ENTRY)), JSON, max_size=3), more=JSON)
@fuzz
def test_sealed_nonsense_as_manifest(top: dict, entry: dict, more: object) -> None:
    """The checksum is right, the content is not."""
    _load(manifest.seal({**MANIFEST, "files": [{**ENTRY, **entry}, more], **top}))
    _load(manifest.seal({**MANIFEST, "files": [{**ENTRY, **entry}]}))


def _reseal(blob: bytearray, nr: int) -> None:
    """Make the checksums right again, as far as the lengths fit into the file."""
    length = struct.unpack_from("<I", blob, 16)[0]
    if 24 + length > len(blob):
        return
    struct.pack_into("<I", blob, 20, crc32c(bytes(blob[8:20]) + bytes(blob[24:24 + length])))
    at = -(-(24 + length) // 64) * 64
    while at + 32 <= len(blob) and any(blob[at:at + 32]):
        size, _, name = struct.unpack_from("<IIH", blob, at + 16)
        end = at + 32 + -(-name // 8) * 8 + size
        if end > len(blob):
            return
        struct.pack_into("<I", blob, at + 28, crc32c(bytes(blob[at + 32:end])))
        struct.pack_into("<Q", blob, at + 8, nr)
        struct.pack_into("<II", blob, at, 0x4644434F, crc32c(bytes(blob[at + 8:at + 32])))
        at = end


@given(edits=st.lists(st.tuples(st.integers(0, 1 << 20), st.binary(min_size=1, max_size=4)), max_size=5),
       seal=st.booleans(), version=st.sampled_from([3, 2]))
@fuzz
def test_a_mutated_log_shows_no_foreign_rows(edits: list[tuple[int, bytes]], seal: bool, version: int) -> None:
    with tempfile.TemporaryDirectory() as d:
        log = LogWriter(Path(d) / "data", version)
        log.file(A, 1, 1, [rows("own", 5)])
        log.rotate()
        log.add(A, rows("hot", 5))
        log.add(B, rows(CANARY, 5))
        blob = bytearray(log.path(log.nr).read_bytes()[:log.pos])
        for at, new in edits:
            at %= len(blob)
            blob[at:at + len(new)] = new[:len(blob) - at]
        if seal:
            _reseal(blob, log.nr)
        log.path(log.nr).write_bytes(blob)
        try:
            # The reader waits for a busy writer before it gives up. There is none here.
            with mock.patch("opencachedb.hot.time.sleep"), TenantScope(log.root, A, threads=1, limits=LIMITS) as s:
                found = repr(s.query("SELECT * FROM usage_events"))
        except (*ALLOWED, *LOG_ERRORS):
            return
        assert CANARY not in found


# What `hot.py` documents or passes on for a damaged log.
LOG_ERRORS: tuple[type[Exception], ...] = (OSError,)


def test_nothing_is_fetched_for_a_report() -> None:
    """DuckDB would otherwise load missing extensions from its own server."""
    with duckdb.connect(config=manifest.OFFLINE) as con:
        for name in manifest.OFFLINE:
            assert con.execute("SELECT current_setting(?)", [name]).fetchone() == (False,)


def test_json_that_the_seed_depends_on() -> None:
    assert json.loads(manifest.seal(MANIFEST))["files"] == [ENTRY]
