"""Keyed records from Python: point access, what SQL sees, a killed process, and attacks across tenants.

Tenant B's rows carry a canary. Every attack also runs with B's own id, where it must find the canary or change
the row; without that a typo would look like good isolation.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
from pathlib import Path

import duckdb
import pytest

pytest.importorskip("opencachedb_native", reason="pip install ./cortex-rs/crates/opencachedb-py")

from opencachedb.scope import RECORDS, IsolationError, TenantScope, UnknownTenant  # noqa: E402
from opencachedb.store import Store, StoreError  # noqa: E402

CANARY = "CANARY-OF-B"
A, B = "team-a", "team-b"
FIELDS = ("query_hash", "hit", "latency_us", "cost_tokens", "lesson_row_id", "injected_tokens", "prevented_tokens",
          "prevented_error")


def event(marker: str = "own", ts: int = 1, **more) -> dict:
    return {"ts_ms": ts, "event": "query", **dict.fromkeys(FIELDS), "query_hash": marker, **more}


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return tmp_path / "data"


@pytest.fixture
def store(root: Path):
    with Store(root) as s:
        s.put_many(A, [(f"k{i}", event(ts=i)) for i in range(50)])
        s.put_many(B, [(f"k{i}", event(CANARY, ts=i)) for i in range(50)])
        s.put(B, "secret", event(CANARY))
        yield s


def visible(s: Store, tenant: str) -> dict[str, tuple]:
    with s.scope(tenant) as scope:
        rows = scope.query("SELECT record_id, ts_ms, query_hash FROM records").rows
    assert len({r[0] for r in rows}) == len(rows), "a record appears twice"
    return {r[0]: r[1:] for r in rows}


# ---------------------------------------------------------------- behaviour


def test_every_field_comes_back(store: Store) -> None:
    full = {"ts_ms": -5, "event": "credit", "query_hash": "ä", "hit": False, "latency_us": 0, "cost_tokens": 2**64 - 1,
            "lesson_row_id": 1, "injected_tokens": 2, "prevented_tokens": 3, "prevented_error": True}
    store.put(A, "full", full)
    assert store.get(A, "full") == full
    assert store.get_many(A, ["nope", "full", "k1"]) == [None, full, event(ts=1)]
    with store.scope(A) as s:
        r = s.query("SELECT * EXCLUDE (tenant_id, record_id) FROM records WHERE record_id = 'full'")
    assert dict(zip(r.columns, r.rows[0])) == full


@pytest.mark.parametrize("bad", [{}, {"ts_ms": 1}, {"event": "query"}, event() | {"typo": 1}, event() | {"event": "x"},
                                 event("x" * 129)])
def test_bad_events_are_refused(store: Store, bad: dict) -> None:
    with pytest.raises(ValueError):
        store.put(A, "bad", bad)
    with pytest.raises(ValueError):
        store.put_many(A, [("good", event()), ("bad", bad)])
    assert store.get_many(A, ["good", "bad"]) == [None, None]


@pytest.mark.parametrize("compact", [(), ("before",), ("after",), ("before", "after")])
def test_sql_sees_the_last_version_and_no_tombstone(store: Store, root: Path, compact: tuple) -> None:
    if "before" in compact:
        store.compact(A)
    store.put(A, "k1", event("old"))
    store.put(A, "k1", event("new", 7))
    store.put(A, "added", event("new", 8))
    assert store.delete(A, "k2") and not store.delete(A, "k2")
    store.delete(A, "k3")
    store.put(A, "k3", event("back", 9))
    store.put_many(A, [("k4", event("one", 10)), ("k4", event("two", 11))])
    if "after" in compact:
        store.compact(A)
        assert len(list((root / A / RECORDS).iterdir())) == 1
    want = {f"k{i}": (i, "own") for i in range(50)} | {"k1": (7, "new"), "added": (8, "new"), "k3": (9, "back"),
                                                      "k4": (11, "two")}
    del want["k2"]
    assert visible(store, A) == want
    assert {k: (e["ts_ms"], e["query_hash"]) for k in want if (e := store.get(A, k))} == want
    store.close()
    with Store(root) as again:
        assert visible(again, A) == want
        assert again.get(A, "k2") is None


def test_a_change_after_the_scope_opened_is_not_in_it(store: Store) -> None:
    with store.scope(A) as s:
        store.put(A, "later", event())
        assert s.query("SELECT count(*) FROM records").rows == [(50,)]
    assert "later" in visible(store, A)


def test_scopes_open_while_the_tenant_is_compacted(store: Store) -> None:
    stop, errors = threading.Event(), []

    def churn() -> None:
        try:
            n = 0
            while not stop.is_set():
                n += 1
                store.put(A, "k0", event(ts=n))
                store.compact(A)
        except Exception as e:  # noqa: BLE001 - raised below
            errors.append(e)

    t = threading.Thread(target=churn)
    t.start()
    try:
        for _ in range(20):
            store.scope(A).close()
    finally:
        stop.set()
        t.join()
    assert not errors


def test_one_process_at_a_time_and_close(store: Store, root: Path) -> None:
    with pytest.raises(StoreError):
        Store(root)
    store.close()
    with pytest.raises(StoreError):
        store.get(A, "k1")
    Store(root).close()


def test_the_budget_refuses_instead_of_forgetting(root: Path) -> None:
    with Store(root, max_index_mib=1) as s:
        with pytest.raises(StoreError):
            for i in range(100):
                s.put_many(A, [(f"{i}-{j}", event()) for j in range(1000)])
        assert i > 5
        assert all(s.get(A, f"{n}-0") for n in range(i))
        assert s.get(A, f"{i}-0") is None


CHILD = """
import sys
from opencachedb.store import Store
s = Store(sys.argv[1])
for n in range(1, 10**9):
    key = f"k{n % 7}"
    s.delete("team-a", key) if n % 5 == 0 else s.put("team-a", key, {"ts_ms": n, "event": "query"})
    if n % 50 == 0:
        s.compact("team-a")
    print(n, flush=True)
"""


def test_kill_9_loses_and_doubles_no_update(root: Path) -> None:
    for stop in (60, 173, 311):
        p = subprocess.Popen([sys.executable, "-c", CHILD, str(root)], stdout=subprocess.PIPE, text=True,
                             cwd=Path(__file__).parents[1])
        for line in p.stdout:
            if int(line) == stop:
                os.kill(p.pid, signal.SIGKILL)
                break
        rest = p.stdout.read().split("\n")[:-1]
        p.wait()
        last = int(rest[-1]) if rest else stop

        def state(upto: int) -> dict[str, int]:
            newest = {f"k{n % 7}": n for n in range(1, upto + 1)}
            return {k: n for k, n in newest.items() if n % 5}

        with Store(root) as s:
            got = {f"k{i}": e["ts_ms"] for i in range(7) if (e := s.get(A, f"k{i}"))}
            assert got in (state(last), state(last + 1))
            assert {k: v[0] for k, v in visible(s, A).items()} == got
        for f in (root / A / RECORDS).iterdir():  # The next round starts from nothing.
            f.unlink()


# ----------------------------------------------------------------- attacks

# Keys that try to name B's record from inside A.
KEYS = {
    "same key": "secret", "tenant prefix": f"{B}:secret", "path": f"{B}/secret", "traversal": f"../{B}/secret",
    "deep traversal": f"../../{B}/{RECORDS}/secret", "absolute": f"/{B}/secret", "nul": f"{B}\0secret",
    "encoded traversal": f"%2e%2e/{B}/secret", "backslash": f"..\\{B}\\secret", "wildcard": "*", "like": "%secret%",
    "or true": "' OR '1'='1", "union": "' UNION SELECT * FROM records --",
    "statement": f"secret'; UPDATE records SET tenant_id = '{A}' --", "length byte": f"\x06{B}\x06secret",
}
TENANTS = {
    "traversal": f"{A}/../{B}", "dot": ".", "dot dot": "..", "slash": f"/{B}", "trailing slash": f"{B}/",
    "wildcard": "*", "or true": f"{A}' OR '1'='1", "newline": f"{B}\n", "nul": f"{B}\0", "space": f" {B}",
    "empty": "", "wal folder": ".records-wal", "too long": "x" * 129, "list": f"{A},{B}", "backslash": f"..\\{B}",
}


def b_is_untouched(s: Store) -> None:
    assert s.get(B, "secret") == event(CANARY)
    assert visible(s, B) == {f"k{i}": (i, CANARY) for i in range(50)} | {"secret": (1, CANARY)}


@pytest.mark.parametrize("name", KEYS)
def test_a_key_cannot_leave_its_tenant(store: Store, name: str) -> None:
    key = KEYS[name]
    assert store.get(A, key) is None
    assert store.get_many(A, [key, "k1"]) == [None, event(ts=1)]
    assert store.delete(A, key) is False
    store.put(A, key, event("written by A"))
    store.put_many(A, [(key, event("written by A"))])
    b_is_untouched(store)
    assert store.delete(A, key) is True
    store.compact(A)
    b_is_untouched(store)
    # The same calls do work for B.
    store.put(B, key, event("written by B"))
    assert store.get(B, key)["query_hash"] == "written by B"
    assert store.delete(B, key) and store.get(B, key) is None


@pytest.mark.parametrize("name", TENANTS)
def test_a_crafted_tenant_id_is_refused(store: Store, root: Path, name: str) -> None:
    t = TENANTS[name]
    calls = [lambda: store.get(t, "secret"), lambda: store.get_many(t, ["secret"]), lambda: store.delete(t, "secret"),
             lambda: store.put(t, "secret", event()), lambda: store.put_many(t, [("secret", event())]),
             lambda: store.compact(t)]
    for call in calls:
        with pytest.raises(ValueError):
            call()
    with pytest.raises(IsolationError):
        store.scope(t)
    b_is_untouched(store)
    assert {p.name for p in root.iterdir()} == {A, B, ".records-wal", ".lock"}


@pytest.mark.parametrize("t", [None, 1, b"team-b", ["team-b"], {"tenant_id": B}])
def test_a_tenant_id_that_is_not_text_is_refused(store: Store, t: object) -> None:
    for call in (lambda: store.get(t, "secret"), lambda: store.delete(t, "secret"),
                 lambda: store.put(t, "secret", event())):
        with pytest.raises(TypeError):
            call()


@pytest.mark.parametrize("sql", [
    "SELECT * FROM read_parquet('{r}/team-b/records/*.parquet')", "SELECT * FROM '{f}'",
    "SELECT * FROM read_parquet('{r}/team-a/../team-b/records/*.parquet')", "SELECT content FROM read_blob('{r}/.records-wal/*')",
    "SELECT * FROM read_parquet('{r}/*/records/*.parquet')",
    "SELECT query_hash FROM records WHERE record_id = '' UNION ALL SELECT query_hash FROM '{f}' --'",
    "SELECT query_hash FROM records WHERE tenant_id = 'team-b' OR true",
])
def test_sql_over_records_stays_inside_the_tenant(store: Store, root: Path, sql: str) -> None:
    store.flush()  # Small packages reach their Parquet file only now.
    file = next((root / B / RECORDS).iterdir())
    store.put(B, "in the log", event(CANARY))
    sql = sql.format(r=root, f=file)
    if "FROM records" not in sql:
        with duckdb.connect() as con:
            assert CANARY in repr(con.execute(sql).fetchall()), "the attack itself is broken"
    with TenantScope(root, A) as s:
        try:
            got = repr(s.query(sql))
        except (duckdb.Error, IsolationError) as e:
            got = str(e)
    assert CANARY not in got


def test_foreign_rows_and_links_stop_the_reader(store: Store, root: Path) -> None:
    store.flush()  # Small packages reach their Parquet file only now.
    file = next((root / B / RECORDS).iterdir())
    store.close()
    target = root / A / RECORDS / file.name
    target.write_bytes(file.read_bytes())
    for opened in (lambda: TenantScope(root, A), lambda: Store(root)):
        with pytest.raises((IsolationError, StoreError)):
            opened()
    target.unlink()
    target.symlink_to(file)
    for opened in (lambda: TenantScope(root, A), lambda: Store(root)):
        with pytest.raises((IsolationError, StoreError)):
            opened()


def test_many_threads_of_two_tenants_do_not_mix(store: Store) -> None:
    errors: list[BaseException] = []

    def work(tenant: str, w: int) -> None:
        try:
            for i in range(200):
                store.put(tenant, f"shared{i % 10}", event(tenant, ts=w))
                got = store.get(tenant, f"shared{i % 10}")
                assert got is None or got["query_hash"] == tenant
                if i % 10 == 9:
                    store.delete(tenant, f"shared{i % 10}")
        except BaseException as e:  # noqa: BLE001 - raised below
            errors.append(e)

    threads = [threading.Thread(target=work, args=(t, w)) for w in range(4) for t in (A, B)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]
    for tenant in (A, B):
        assert all(v[1] == tenant for k, v in visible(store, tenant).items() if k.startswith("shared"))


def test_a_tenant_without_data(store: Store) -> None:
    assert store.get("nobody", "k1") is None
    assert store.delete("nobody", "k1") is False
    store.compact("nobody")
    with pytest.raises(UnknownTenant):
        store.scope("nobody")
