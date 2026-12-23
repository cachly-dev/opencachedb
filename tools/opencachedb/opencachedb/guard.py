"""What a query may do and how much it may take: used by `scope.py` for every statement of a tenant."""

from __future__ import annotations

import re
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, NamedTuple

import duckdb


class IsolationError(Exception):
    """The request or the files on disk would break tenant isolation."""


class LimitExceeded(Exception):
    """The query took more time or returned more data than `Limits` allows."""


class Limits(NamedTuple):
    """Per query. Together with `memory_limit` they keep one tenant from starving the others."""

    seconds: float = 30.0
    rows: int = 1_000_000
    result_bytes: int = 256 << 20  # Rough size of the values handed to Python.
    sql_chars: int = 65_536  # Planning time can grow with the square of the length and cannot be interrupted.


# A WITH clause may hold INSERT, UPDATE, DELETE and COPY TO since DuckDB 2.0, and the statement still counts as a
# SELECT. So every node of the parsed query must be one that only reads; new kinds are refused until listed here.
_READING = {"SELECT_NODE", "SET_OPERATION_NODE", "RECURSIVE_CTE_NODE", "CTE_NODE"}
# They run SQL from a string, which the parsed query does not show. dbgen and dsdgen create tables.
_REFUSED_FUNCTIONS = {"query", "json_execute_serialized_sql", "dbgen", "dsdgen"}
# Quotes inside JSON strings are escaped, so text from the query can never look like one of these keys.
_NODE = re.compile(r'"type":"(\w+_NODE)"')
_FUNCTION = re.compile(r'"function_name":"((?:[^"\\]|\\.)*)"')


def check_sql(cur: duckdb.DuckDBPyConnection, sql: str, limits: Limits) -> None:
    """Exactly one statement that only reads."""
    if len(sql) > limits.sql_chars:
        raise LimitExceeded(f"the query is longer than {limits.sql_chars} characters")
    try:
        sql.encode()
    except UnicodeEncodeError:
        # DuckDB's binding would answer with a TypeError, which no caller expects from a query.
        raise IsolationError("the query holds characters that are not valid Unicode") from None
    statements = cur.extract_statements(sql)
    if len(statements) != 1 or statements[0].type != duckdb.StatementType.SELECT:
        raise IsolationError("exactly one SELECT statement is allowed")
    tree = cur.execute("SELECT json_serialize_sql($1::VARCHAR)", [sql]).fetchone()[0]
    nodes = set(_NODE.findall(tree))
    if not nodes:
        raise IsolationError("exactly one SELECT statement is allowed, and it must be possible to check it")
    if nodes - _READING:
        raise IsolationError("a SELECT statement must not write, not even inside WITH")
    if refused := {f.lower() for f in _FUNCTION.findall(tree)} & _REFUSED_FUNCTIONS:
        raise IsolationError(f"function {min(refused)} is not allowed")


def _size(value: Any) -> int:
    """Rough and cheap: 8 bytes per value plus the length of texts."""
    size, todo = 0, [value]
    while todo:
        v = todo.pop()
        size += 8
        if isinstance(v, (str, bytes)):
            size += len(v)
        elif isinstance(v, (list, tuple)):
            todo += v
        elif isinstance(v, dict):
            todo += v
            todo += v.values()
    return size


_SMALL = {int, float, bool, type(None)}


def fetch(cur: duckdb.DuckDBPyConnection, limits: Limits) -> list[tuple[Any, ...]]:
    # One row at a time: a hundred rows can share one huge text in DuckDB, but each becomes a copy in Python.
    rows: list[tuple[Any, ...]] = []
    room, one, small = limits.result_bytes, cur.fetchone, _SMALL
    fixed = 8 * len(cur.description)
    while (row := one()) is not None:
        room -= fixed
        for v in row:
            if type(v) is str:
                room -= len(v)
            elif type(v) not in small:
                room -= _size(v)
        if room < 0:
            raise LimitExceeded(f"the result is larger than {limits.result_bytes} bytes")
        if len(rows) == limits.rows:
            raise LimitExceeded(f"the result has more than {limits.rows} rows")
        rows.append(row)
    return rows


class _Watchdog:
    """Interrupts queries that run too long. One thread for the whole process, asleep almost all the time."""

    def __init__(self) -> None:
        self._changed = threading.Condition()
        self._due: dict[object, tuple[float, duckdb.DuckDBPyConnection]] = {}
        self._wake = float("inf")
        self._thread: threading.Thread | None = None

    @contextmanager
    def limit(self, cur: duckdb.DuckDBPyConnection, seconds: float) -> Iterator[None]:
        key, due = object(), time.monotonic() + seconds
        with self._changed:
            self._due[key] = due, cur
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._run, daemon=True, name="ocdb-watchdog")
                self._thread.start()
            elif due < self._wake:
                self._changed.notify()
        try:
            yield
        except duckdb.InterruptException:
            if time.monotonic() < due:
                raise
            raise LimitExceeded(f"the query ran longer than {seconds:g} s") from None
        finally:
            # Under the lock, so an interrupt can never hit the next query of this cursor.
            with self._changed:
                self._due.pop(key, None)

    def _run(self) -> None:
        with self._changed:
            while True:
                now = time.monotonic()
                for key in [k for k, (due, _) in self._due.items() if due <= now]:
                    self._due.pop(key)[1].interrupt()
                self._wake = min((due for due, _ in self._due.values()), default=float("inf"))
                self._changed.wait(None if self._wake == float("inf") else self._wake - now)


watchdog = _Watchdog()


def exact(path: Path | str) -> str:
    """The path as a DuckDB pattern that matches only itself, even if a folder is called `data[1]`."""
    return re.sub(r"[*?\[]", lambda m: f"[{m[0]}]", str(path))
