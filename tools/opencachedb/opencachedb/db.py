"""Load a snapshot into DuckDB and create the views."""

from __future__ import annotations

import datetime as dt
from importlib import resources
from pathlib import Path

import duckdb

from . import manifest
from .guard import exact

# View -> the table without which it says nothing.
VIEWS = {
    "v_team_roi": "usage_events",
    "v_agent_brier_reputation": "claims_and_reputation",
    "v_stale_and_conflict_audit": "temporal_edges",
    "v_cache_cost_hotspots": "usage_events",
    "v_cache_miss_windows": "cache_telemetry",
}
EPOCH = dt.datetime(1970, 1, 1)


def sql(name: str) -> str:
    return resources.files("opencachedb").joinpath("sql", f"{name}.sql").read_text("utf-8")


def description(view: str) -> str:
    """The comment lines at the top of a view file."""
    lines = []
    for line in sql(view).splitlines():
        if not line.startswith("--"):
            break
        lines.append(line[2:].strip())
    return " ".join(lines)


def _check_time_unit(con: duckdb.DuckDBPyConnection, unit: str, created: dt.datetime) -> None:
    """cortex-store leaves the unit to its caller, so a wrong guess must not pass silently."""
    newest = con.execute("SELECT max(recorded_at) FROM lessons").fetchone()[0]
    if not newest:
        return
    seconds = newest / (1000 if unit == "ms" else 1)
    age = (created - EPOCH).total_seconds() - seconds
    if not -365 * 86400 < age < 30 * 365 * 86400:
        other = "s" if unit == "ms" else "ms"
        raise ValueError(f"lesson times do not look like {unit!r} (newest recorded_at: {newest}); "
                         f"try --lesson-time-unit {other}")


def load(root: Path, as_of: dt.datetime | None = None, lesson_time_unit: str = "s",
         database: str = ":memory:") -> tuple[duckdb.DuckDBPyConnection, manifest.Manifest]:
    m = manifest.load(root)
    created = EPOCH + dt.timedelta(milliseconds=m.created_at_ms)
    con = duckdb.connect(database, config=manifest.OFFLINE)
    try:
        con.execute("SET TimeZone = 'UTC'")
        con.execute(sql("00_schema"))
        at = as_of.astimezone(dt.timezone.utc).replace(tzinfo=None) if as_of else created
        con.execute("INSERT INTO snapshot VALUES (?, ?, ?)", [m.tenant_id, at, lesson_time_unit])
        for table, entry in m.files.items():
            path = root / entry["path"]
            if not manifest.is_regular(path):
                raise manifest.ManifestError([f"{entry['path']} is missing or not a regular file"])
            # Named columns: a new column in the export is ignored, a missing one is an error.
            columns = ", ".join(r[0] for r in con.execute(f"DESCRIBE {table}").fetchall())
            con.execute(f"INSERT INTO {table} SELECT {columns} FROM read_parquet(?, hive_partitioning = false)",
                        [exact(path)])
            # Even without --verify-manifest: a report must never mix tenants.
            if con.execute(f"SELECT count(*) FROM {table} WHERE tenant_id IS DISTINCT FROM ?",
                           [m.tenant_id]).fetchone()[0]:
                raise manifest.ManifestError([f"{entry['path']} holds rows that do not belong to {m.tenant_id!r}"])
        _check_time_unit(con, lesson_time_unit, created)
        for name in VIEWS:
            con.execute(sql(name))
    except BaseException:
        con.close()
        if database != ":memory:":
            Path(database).unlink(missing_ok=True)  # We created it; half a database helps nobody.
        raise
    return con, m
