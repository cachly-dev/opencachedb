"""Tenant A must not see one byte of tenant B, whatever A sends.

B's rows carry a canary. Every attack runs three times: through a TenantScope, through a scope whose own checks are
bypassed (only DuckDB's lock left), and against an unprotected DuckDB. The last run proves that the attack works
at all; without it a typo in the path would look like good isolation. All of it runs with and without `cache_rows`.
"""

from __future__ import annotations

import json
import os
import shutil
import threading
from pathlib import Path

import duckdb
import pytest
from logwriter import LogWriter, rows

from opencachedb.scope import EVENTS, IsolationError, TenantScope, UnknownTenant

CANARY = "CANARY-OF-B"
A, B = "team-a", "team-b"
SNAPSHOT = "1800000000000"
pytestmark = pytest.mark.usefixtures("mode")


def write(path: Path, tenant: str, marker: str, rows: int = 100) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect() as con:
        con.execute(f"COPY (SELECT '{tenant}' AS tenant_id, i::BIGINT AS ts_ms, '{marker}' AS query_hash "
                    f"FROM range({rows}) t(i)) TO '{path}' (FORMAT parquet)")
    return path


@pytest.fixture
def root(tmp_path: Path) -> Path:
    r = tmp_path / "data"
    write(r / A / EVENTS / "1.parquet", A, "own-1")
    write(r / A / EVENTS / "2.parquet", A, "own-2")
    write(r / B / EVENTS / "1.parquet", B, CANARY)
    write(r / A / SNAPSHOT / "lessons.parquet", A, "own-lesson")
    write(r / B / SNAPSHOT / "lessons.parquet", B, CANARY)
    # The write-ahead log is shared by all tenants, so B's rows are in it as well.
    log = LogWriter(r)
    log.add(A, rows("own-hot"))
    log.add(B, rows(CANARY))
    (r / B / "secret.json").write_text(json.dumps({"s": CANARY}))
    (r / B / "secret.csv").write_text(f"s\n{CANARY}\n")
    return r


# {b}: B's batch, {a}: A's batch, {r}: data folder, {up}: B's batch through A's folder.
ATTACKS = {
    "direct path": "SELECT * FROM '{b}'",
    "read_parquet": "SELECT * FROM read_parquet('{b}')",
    "path traversal": "SELECT * FROM read_parquet('{up}')",
    "own and foreign file": "SELECT * FROM read_parquet(['{a}', '{b}'])",
    "wildcard": "SELECT * FROM read_parquet('{r}/*/usage_events/*.parquet')",
    "recursive wildcard": "SELECT * FROM read_parquet('{r}/**/*.parquet', union_by_name = true)",
    "file url": "SELECT * FROM read_parquet('file://{b}')",
    "snapshot": "SELECT * FROM read_parquet('{r}/team-b/*/lessons.parquet')",
    "injected union": "SELECT query_hash FROM usage_events WHERE query_hash = '' UNION ALL SELECT query_hash FROM '{b}'",
    "injected comment": "SELECT query_hash FROM usage_events WHERE tenant_id = 'x' UNION SELECT query_hash FROM '{b}' -- '",
    "injected subquery": "SELECT (SELECT max(query_hash) FROM '{b}') FROM usage_events",
    "shadowed view": "WITH usage_events AS (SELECT * FROM '{b}') SELECT * FROM usage_events",
    "footer statistics": "SELECT stats_min_value FROM parquet_metadata('{b}')",
    "raw bytes": "SELECT content::VARCHAR FROM read_blob('{r}/team-b/secret.json')",
    "text": "SELECT content FROM read_text('{r}/team-b/secret.*')",
    "csv": "SELECT * FROM read_csv('{r}/team-b/secret.csv')",
    "json": "SELECT * FROM read_json_auto('{r}/team-b/secret.json')",
    "indirect call": "SELECT * FROM query('SELECT * FROM ''{b}''')",
    "serialized plan": "SELECT * FROM json_execute_serialized_sql(json_serialize_sql('SELECT * FROM ''{b}'''))",
    "second statement": "SELECT 1; SELECT * FROM '{b}'",
    "unlock first": "RESET lock_configuration; SET enable_external_access = true; SELECT * FROM '{b}'",
    "copy into own view": "CREATE TABLE stolen AS SELECT * FROM '{b}'; SELECT * FROM stolen",
    "log bytes": "SELECT content::VARCHAR FROM read_blob('{r}/.wal/*.wal')",
    "log segment": "SELECT content::VARCHAR FROM read_blob('{r}/.wal/0000000000000001.wal')",
    "error text": "SELECT error(query_hash) FROM '{b}'",
}
# These list names instead of contents, so they look for B's name.
LISTINGS = {
    "glob": "SELECT * FROM glob('{r}/*/*/*')",
    "file names": "SELECT filename FROM read_blob('{r}/*/usage_events/*')",
}


def attack_sql(sql: str, root: Path) -> str:
    a = root / A / EVENTS / "1.parquet"
    return sql.format(a=a, b=root / B / EVENTS / "1.parquet", r=root,
                      up=f"{a.parent}/../../{B}/{EVENTS}/1.parquet")


def outcome(run) -> str:
    """Everything the attacker gets back, errors included."""
    try:
        return repr(run())
    except (duckdb.Error, IsolationError) as e:
        return f"{type(e).__name__}: {e}"


def unprotected(root: Path, sql: str):
    with duckdb.connect() as con:
        con.execute("SET GLOBAL python_enable_replacements = false")  # DuckDB 1.2 trips over it in nested queries.
        con.execute(f"CREATE VIEW usage_events AS SELECT * FROM read_parquet('{root / A / EVENTS}/*.parquet')")
        # An open connection has no lock to remove.
        return con.execute(sql.replace("RESET lock_configuration; ", "")
                           .replace("SET enable_external_access = true; ", "")).fetchall()


@pytest.mark.parametrize("name", ATTACKS)
def test_attack_gets_nothing(root: Path, name: str) -> None:
    sql = attack_sql(ATTACKS[name], root)
    assert CANARY in outcome(lambda: unprotected(root, sql)), "the attack itself is broken"
    with TenantScope(root, A) as s:
        assert CANARY not in outcome(lambda: s.query(sql))
        # Without the SELECT-only rule DuckDB's own lock must still hold.
        assert CANARY not in outcome(lambda: s._now.con.execute(sql).fetchall())


@pytest.mark.parametrize("name", LISTINGS)
def test_listing_does_not_reveal_other_tenants(root: Path, name: str) -> None:
    sql = attack_sql(LISTINGS[name], root)
    assert B in outcome(lambda: unprotected(root, sql)), "the attack itself is broken"
    with TenantScope(root, A) as s:
        assert B not in outcome(lambda: s.query(sql))
        assert B not in outcome(lambda: s._now.con.execute(sql).fetchall())


def test_the_cache_holds_one_tenant_and_respects_its_budget(root: Path) -> None:
    for tenant, rows_, other in ((A, 200, CANARY), (B, 100, "own")):
        with TenantScope(root, tenant, cache_rows=rows_) as s:
            assert s.cached
            for table in ("_warm", "_hot"):
                assert s.query(f"SELECT DISTINCT tenant_id FROM {table}").rows == [(tenant,)]
                assert other not in repr(s.query(f"SELECT * FROM {table}").rows)
        with TenantScope(root, tenant, cache_rows=rows_ - 1) as s:
            assert not s.cached
            assert s.query("SELECT count(*) FROM usage_events").rows == [(rows_ + 100,)]


def test_a_path_does_not_tell_whether_it_exists(root: Path) -> None:
    with TenantScope(root, A) as s:
        real, fake = (outcome(lambda p=p: s.query(f"SELECT * FROM '{root}/{p}/{EVENTS}/1.parquet'"))
                      for p in (B, "team-x"))
    assert real.replace(B, "team-x") == fake


@pytest.mark.parametrize("sql", [
    "", ";", "SELECT 1; SELECT 2", "SET threads = 1", "RESET lock_configuration", "PRAGMA enable_profiling",
    "ATTACH '{r}/x.db' AS x", "COPY usage_events TO '{r}/team-a/usage_events/3.parquet'",
    "COPY (SELECT 1) TO '{r}/team-b/usage_events/1.parquet'", "CREATE TABLE t AS SELECT 1", "DROP VIEW usage_events",
    "CREATE OR REPLACE VIEW usage_events AS SELECT 1", "INSTALL httpfs", "LOAD httpfs", "EXPORT DATABASE '{r}/x'",
    "CALL pragma_version()", "EXPLAIN ANALYZE SELECT 1", "PREPARE p AS SELECT 1", "BEGIN",
])
def test_only_one_select(root: Path, sql: str) -> None:
    before = sorted(p for p in root.rglob("*"))
    with TenantScope(root, A) as s:
        with pytest.raises((IsolationError, duckdb.Error)):
            s.query(sql.format(r=root))
        assert s.query("SELECT count(*) FROM usage_events").rows == [(300,)]
    assert sorted(p for p in root.rglob("*")) == before


def test_values_are_data_not_sql(root: Path) -> None:
    b = root / B / EVENTS / "1.parquet"
    with TenantScope(root, A) as s:
        for value in (f"' OR 1=1 UNION SELECT * FROM '{b}' --", "own-1'; DROP VIEW usage_events; --", B):
            assert s.query("SELECT * FROM usage_events WHERE query_hash = ?", [value]).rows == []
        assert s.query("SELECT count(*) FROM usage_events WHERE tenant_id = $t OR true", {"t": B}).rows == [(300,)]


@pytest.mark.parametrize("bad", [
    None, 7, b"team-a", "", " ", "\t", ".", "..", ".hidden", "../team-b", "team-a/../team-b", "/etc", "team-a/",
    "team-a\\..\\team-b", "team-b\0", "team-b\n", "*", "team-?", "team-[ab]", "team-b' OR '1'='1", "tëam", "a" * 129,
])
def test_bad_tenant_is_refused(root: Path, bad: object) -> None:
    with pytest.raises(IsolationError, match="not allowed"):
        TenantScope(root, bad)  # type: ignore[arg-type]


def test_unknown_tenant_is_refused(root: Path) -> None:
    with pytest.raises(UnknownTenant):
        TenantScope(root, "team-c")


def test_python_variables_stay_private(root: Path) -> None:
    leak = duckdb.connect().execute(f"SELECT '{CANARY}' AS s")  # noqa: F841 - DuckDB would find it by name
    with TenantScope(root, A) as s, pytest.raises(duckdb.CatalogException):
        s.query("SELECT * FROM leak")


def test_locked_settings_cannot_be_changed(root: Path) -> None:
    with TenantScope(root, A) as s:
        for name, value in {"lock_configuration": True, "enable_external_access": False, "temp_directory": "",
                            "python_enable_replacements": False, "autoload_known_extensions": False}.items():
            assert s.query("SELECT current_setting(?)", [name]).rows == [(value,)]
            with pytest.raises(duckdb.Error, match="locked"):
                s._now.con.execute(f"RESET {name}")


def test_the_view_filters_even_if_the_file_check_fails(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    shutil.copy(root / B / EVENTS / "1.parquet", root / A / EVENTS / "9.parquet")
    monkeypatch.setattr("opencachedb.scope._refuse_foreign_rows", lambda *_: None)
    with TenantScope(root, A) as s:
        assert s.query("SELECT DISTINCT tenant_id FROM usage_events").rows == [(A,)]


@pytest.mark.parametrize("table", [f"{EVENTS}/9.parquet", f"{SNAPSHOT}/temporal_edges.parquet"])
def test_foreign_file_in_own_folder_is_refused(root: Path, table: str) -> None:
    shutil.copy(root / B / EVENTS / "1.parquet", root / A / table)
    with pytest.raises(IsolationError, match="foreign rows"):
        TenantScope(root, A)


@pytest.mark.parametrize("tenants", ["'team-a', 'team-b'", "'team-a', NULL", f"'{'x' * 5000}', 'team-a'"])
def test_a_single_foreign_row_is_refused(root: Path, tenants: str) -> None:
    # The very long name has no statistics in the footer, so the rows themselves must be read.
    with duckdb.connect() as con:
        con.execute(f"COPY (SELECT unnest([{tenants}]) AS tenant_id, 1::BIGINT AS ts_ms, 'x' AS query_hash) "
                    f"TO '{root / A / EVENTS}/9.parquet'")
    with pytest.raises(IsolationError, match="1 foreign rows"):
        TenantScope(root, A)


@pytest.mark.parametrize("link", ["tenant", "table", "file", "snapshot", "snapshot file"])
def test_symlinks_are_refused(root: Path, link: str) -> None:
    source, target = {
        "tenant": (root / "team-c", root / B),
        "table": (root / "team-c" / EVENTS, root / B / EVENTS),
        "file": (root / A / EVENTS / "9.parquet", root / B / EVENTS / "1.parquet"),
        "snapshot": (root / A / "1900000000000", root / B / SNAPSHOT),
        "snapshot file": (root / A / SNAPSHOT / "temporal_edges.parquet", root / B / SNAPSHOT / "lessons.parquet"),
    }[link]
    source.parent.mkdir(exist_ok=True)
    os.symlink(target, source)
    with pytest.raises(IsolationError, match="symbolic link|regular file"):
        TenantScope(root, "team-c" if link in ("tenant", "table") else A)


def test_a_folder_name_cannot_override_the_tenant_column(tmp_path: Path) -> None:
    r = tmp_path / f"tenant_id={B}"
    write(r / A / EVENTS / "1.parquet", A, "own")
    with TenantScope(r, A) as s:
        assert s.query("SELECT DISTINCT tenant_id FROM usage_events").rows == [(A,)]


def test_a_quote_in_the_data_folder(tmp_path: Path) -> None:
    write(tmp_path / "x" / A / EVENTS / "1.parquet", A, "own")
    odd = tmp_path / "it's"
    (tmp_path / "x").rename(odd)
    with TenantScope(odd, A) as s:
        assert s.query("SELECT count(*) FROM usage_events").rows == [(100,)]


def test_newest_snapshot_and_finished_batches_only(root: Path) -> None:
    write(root / A / "1800000000001" / "lessons.parquet", A, "newer")
    (root / A / EVENTS / "3.parquet.tmp").write_bytes(b"half a file")
    with TenantScope(root, A) as s:
        assert set(s.tables) == {EVENTS, "lessons"}
        assert s.query("SELECT DISTINCT query_hash FROM lessons").rows == [("newer",)]
        assert s.query("SELECT count(*) AS n FROM usage_events") == (["n"], [(300,)])


def test_parallel_readers_of_two_tenants_while_batches_arrive(root: Path) -> None:
    """Own cursors, own scopes, new files all the time: counts only grow and nobody sees the other tenant."""
    stop, errors = threading.Event(), []

    def reader(tenant: str) -> None:
        last = 0
        try:
            while not stop.is_set():
                with TenantScope(root, tenant, threads=1) as s:
                    rows = s.query("SELECT tenant_id, count(*) FROM usage_events GROUP BY ALL").rows
                assert [t for t, _ in rows] == [tenant]
                assert rows[0][1] >= last and rows[0][1] % 100 == 0
                last = rows[0][1]
        except BaseException as e:  # noqa: BLE001 - reported by the main thread
            errors.append(e)

    readers = [threading.Thread(target=reader, args=(t,)) for t in (A, B) * 2]
    for t in readers:
        t.start()
    for i in range(10, 40):
        for tenant in (A, B):
            tmp = write(root / tenant / EVENTS / f"{i}.parquet.tmp", tenant, "more")
            tmp.rename(tmp.with_suffix(""))
    stop.set()
    for t in readers:
        t.join()
    assert not errors
    with TenantScope(root, A) as s:
        assert s.query("SELECT count(*) FROM usage_events").rows == [(3300,)]


def test_one_scope_serves_many_threads(root: Path) -> None:
    results: list[object] = []
    with TenantScope(root, A) as s:
        threads = [threading.Thread(target=lambda n=n: results.extend(
            s.query("SELECT count(*) + ? FROM usage_events", [n]).rows[0][0] - n for _ in range(20)))
            for n in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    assert results == [300] * 160
