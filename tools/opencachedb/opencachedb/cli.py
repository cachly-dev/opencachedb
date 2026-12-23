"""opencachedb-query: reports from an openCacheDB snapshot."""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

import duckdb

from . import db, demo, manifest, report


def _time(text: str) -> dt.datetime:
    try:
        t = dt.datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not an ISO time") from None
    return t if t.tzinfo else t.replace(tzinfo=dt.timezone.utc)


def _positive(text: str) -> int:
    if not text.isdecimal() or int(text) < 1:
        raise argparse.ArgumentTypeError(f"{text!r} is not a positive number")
    return int(text)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="opencachedb-query",
        description="Reports from an openCacheDB Parquet snapshot. Runs offline.",
        epilog="Exit codes: 0 ok, 1 error or damaged snapshot, 2 wrong usage.",
    )
    p.add_argument("snapshot", type=Path, help="folder with the Parquet files and the manifest")
    p.add_argument("--verify-manifest", action="store_true",
                   help="check SHA-256, size, row count and tenant first; alone, only check")
    p.add_argument("--view", action="append", choices=db.VIEWS, help="repeatable; default: all")
    p.add_argument("--format", choices=("markdown", "json"), help="default: markdown")
    p.add_argument("--out", type=Path, help="write the report to a file instead of stdout")
    p.add_argument("--limit", type=_positive, default=20, help="rows per view (default: 20)")
    p.add_argument("--as-of", type=_time, help="reference time for the audit (default: created_at)")
    p.add_argument("--lesson-time-unit", choices=("s", "ms"), default="s",
                   help="unit of the times in lessons.parquet, set by whoever fills cortex-store (default: s)")
    p.add_argument("--save-db", type=Path, help="also write tables and views to a new DuckDB file")
    p.add_argument("--generate-demo", action="store_true", help="write a demo snapshot into the folder and stop")
    p.add_argument("--seed", type=int, default=42, help="seed for the demo (default: 42)")
    return p


def _query(con: duckdb.DuckDBPyConnection, m: manifest.Manifest, view: str, limit: int) -> report.Section:
    cur = con.execute(f"SELECT * FROM {view} LIMIT {limit + 1}")
    columns = [c[0] for c in cur.description]
    rows = cur.fetchall()
    return report.Section(view, db.description(view), columns, rows[:limit], truncated=len(rows) > limit,
                          missing_source=None if db.VIEWS[view] in m.files else db.VIEWS[view])


def _run(a: argparse.Namespace) -> int:
    if a.generate_demo:
        if a.snapshot.exists() and (not a.snapshot.is_dir() or any(a.snapshot.iterdir())):
            print(f"error: {a.snapshot} already exists and is not an empty folder", file=sys.stderr)
            return 1
        demo.write_snapshot(a.snapshot, demo.demo_rows(a.seed))
        print(f"demo snapshot written to {a.snapshot} (invented data, seed {a.seed})", file=sys.stderr)
        return 0

    if a.verify_manifest:
        m = manifest.verify(a.snapshot)
        print(f"manifest: ok, {len(m.files)} files unchanged", file=sys.stderr)
        if not (a.view or a.format or a.out or a.save_db):
            return 0

    if a.save_db and a.save_db.exists():
        raise FileExistsError(f"{a.save_db} already exists")
    con, m = db.load(a.snapshot, a.as_of, a.lesson_time_unit, str(a.save_db or ":memory:"))
    with con:
        tenant, as_of = con.execute("SELECT tenant_id, as_of FROM snapshot").fetchone()
        sections = [_query(con, m, v, a.limit) for v in dict.fromkeys(a.view or db.VIEWS)]
    meta = {"tenant_id": tenant, "as_of": as_of.isoformat() + "Z", "manifest_verified": a.verify_manifest}
    text = (report.to_json if a.format == "json" else report.to_markdown)(meta, sections)
    if a.out:
        a.out.write_text(text, "utf-8")
    else:
        sys.stdout.write(text)
    return 0


def main(argv: list[str] | None = None) -> int:
    a = parser().parse_args(argv)
    try:
        return _run(a)
    except manifest.ManifestError as e:
        for line in e.errors:
            print(f"error: {line}", file=sys.stderr)
        return 1
    except (duckdb.Error, OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
