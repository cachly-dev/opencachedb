import json
import os
import subprocess
import sys

import duckdb
import pytest

from opencachedb import db
from opencachedb.cli import main
from opencachedb.demo import demo_rows, write_snapshot
from opencachedb.manifest import MANIFEST, TABLES, ManifestError, load, seal, sha256


@pytest.fixture
def snap(tmp_path):
    write_snapshot(tmp_path / "s", demo_rows(queries=300))
    return tmp_path / "s"


def edit(snap, change):
    m = json.loads((snap / MANIFEST).read_text())
    del m["crc32c"]
    change(m)
    (snap / MANIFEST).write_bytes(seal(m))  # As if written that way: the checksum fits, the content does not.


def test_demo_is_reproducible(tmp_path):
    def files(name, seed):
        write_snapshot(tmp_path / name, demo_rows(seed, queries=300))
        return {f: (tmp_path / name / f).read_bytes() for f in (*(f"{t}.parquet" for t in TABLES), MANIFEST)}

    assert files("a", 1) == files("b", 1)
    assert files("c", 2)["usage_events.parquet"] != files("a", 1)["usage_events.parquet"]


def test_demo_does_not_overwrite(snap, capsys):
    before = sha256(snap / MANIFEST)
    assert main([str(snap), "--generate-demo"]) == 1
    assert sha256(snap / MANIFEST) == before


def test_verify_only_prints_no_report(snap, capsys):
    assert main([str(snap), "--verify-manifest"]) == 0
    out = capsys.readouterr()
    assert out.out == "" and "5 files unchanged" in out.err


def flip_byte(snap):
    p = snap / "lessons.parquet"
    b = bytearray(p.read_bytes())
    b[len(b) // 2] ^= 1
    p.write_bytes(b)


def link(snap):
    p = snap / "lessons.parquet"
    p.rename(snap / "elsewhere")
    os.symlink("elsewhere", p)


def foreign_tenant(snap):
    edit(snap, lambda m: m.update(tenant_id="someone-else"))


@pytest.mark.parametrize(("damage", "message"), [
    (flip_byte, "SHA-256 does not match"),
    (link, "not a regular file"),
    (foreign_tenant, "do not belong to tenant"),
    (lambda s: (s / "lessons.parquet").unlink(), "lessons.parquet is missing"),
    (lambda s: (s / "lessons.parquet").write_bytes(b""), "0 bytes, manifest says"),
    (lambda s: (s / MANIFEST).unlink(), "is not readable"),
    (lambda s: (s / MANIFEST).write_text("{"), "not valid JSON"),
    (lambda s: (s / MANIFEST).write_text("[]"), "not a JSON object"),
    (lambda s: edit(s, lambda m: m.update(format_version=3)), "unknown format_version 3"),
    (lambda s: edit(s, lambda m: m.update(tenant_id=" ")), "'tenant_id' is missing or empty"),
    (lambda s: edit(s, lambda m: m.update(created_at_ms="yesterday")), "'created_at_ms'"),
    (lambda s: edit(s, lambda m: m.update(files=[])), "'files' is missing or empty"),
    (lambda s: edit(s, lambda m: m["files"].append(m["files"][0])), "listed twice"),
    (lambda s: edit(s, lambda m: m["files"][0].update(path="../secret")), "is not allowed"),
    (lambda s: edit(s, lambda m: m["files"][0].update(table="passwords")), "is not known"),
    (lambda s: edit(s, lambda m: m["files"][0].update(rows=1)), "rows, manifest says 1"),
])
def test_damage_is_reported_and_stops_the_report(snap, capsys, damage, message):
    damage(snap)
    assert main([str(snap), "--verify-manifest", "--format", "json"]) == 1
    out = capsys.readouterr()
    assert message in out.err and out.out == ""


def test_every_flipped_bit_of_the_manifest_is_found(snap):
    path = snap / MANIFEST
    whole, want = path.read_bytes(), load(snap)
    for bit in range(len(whole) * 8):
        damaged = bytearray(whole)
        damaged[bit // 8] ^= 1 << bit % 8
        path.write_bytes(damaged)
        with pytest.raises(ManifestError):
            load(snap)
    path.write_bytes(whole)
    assert load(snap) == want


def test_version_1_has_no_checksum_and_is_still_read(snap):
    m = json.loads((snap / MANIFEST).read_text())
    del m["crc32c"]
    (snap / MANIFEST).write_text(json.dumps(m))
    with pytest.raises(ManifestError, match="'crc32c' is missing"):
        load(snap)
    (snap / MANIFEST).write_text(json.dumps({**m, "format_version": 1}))
    assert load(snap).tenant_id == m["tenant_id"]


def test_json_report(snap, tmp_path):
    out = tmp_path / "r.json"
    assert main([str(snap), "--format", "json", "--out", str(out), "--limit", "2"]) == 0
    doc = json.loads(out.read_text())
    assert (doc["tenant_id"], doc["as_of"], doc["manifest_verified"]) == ("demo-team", "2026-12-01T12:00:00Z", False)
    assert list(doc["views"]) == list(db.VIEWS)
    for view in doc["views"].values():
        assert len(view["rows"]) == 2 and view["truncated"] and list(view["rows"][0]) == view["columns"]


def test_markdown_report_escapes_user_text(tmp_path, capsys):
    key = "a|b\n<img src=x> [x](y)\u202e"
    rows = {"lessons": [{"row_id": 1, "key": key}],
            "usage_events": [{"event": "recall", "lesson_row_id": 1, "injected_tokens": 1}]}
    write_snapshot(tmp_path / "s", rows)
    assert main([str(tmp_path / "s"), "--view", "v_team_roi", "--format", "markdown"]) == 0
    text = capsys.readouterr().out
    assert r"| a\|b \<img src=x\> \[x\](y)  |" in text
    assert "v_cache_cost_hotspots" not in text


def test_folder_name_with_quote(tmp_path, capsys):
    write_snapshot(tmp_path / "it's", {"lessons": []})
    assert main([str(tmp_path / "it's")]) == 0
    assert "No rows." in capsys.readouterr().out


def test_missing_snapshot_is_one_clear_error(tmp_path):
    r = subprocess.run([sys.executable, "-m", "opencachedb.cli", str(tmp_path / "none")], capture_output=True, text=True)
    assert r.returncode == 1 and r.stderr.startswith("error:") and "Traceback" not in r.stderr


@pytest.mark.parametrize("args", [["--limit", "0"], ["--limit", "x"], ["--as-of", "soon"], ["--view", "nope"], ["--lesson-time-unit", "h"]])
def test_wrong_usage(snap, args):
    with pytest.raises(SystemExit) as e:
        main([str(snap), *args])
    assert e.value.code == 2


def test_what_the_exporter_writes_today_reports_missing_sources(tmp_path, capsys):
    rows = {t: r for t, r in demo_rows(queries=10).items() if t != "usage_events"}
    write_snapshot(tmp_path / "s", rows)
    assert main([str(tmp_path / "s"), "--verify-manifest", "--format", "json"]) == 0
    views = json.loads(capsys.readouterr().out)["views"]
    missing = {name for name, v in views.items() if v["missing_source"]}
    assert missing == {"v_team_roi", "v_cache_cost_hotspots"}
    assert all(bool(v["rows"]) != (name in missing) for name, v in views.items())
    assert main([str(tmp_path / "s"), "--view", "v_team_roi"]) == 0
    assert "`usage_events.parquet` is not part of this snapshot" in capsys.readouterr().out


def test_file_that_is_not_in_the_manifest_is_ignored(snap, capsys):
    edit(snap, lambda m: m.update(files=[e for e in m["files"] if e["table"] != "usage_events"]))
    assert main([str(snap), "--view", "v_team_roi"]) == 0
    assert "No rows." in capsys.readouterr().out


def test_missing_column_is_an_error_and_an_extra_one_is_not(snap, capsys):
    def rewrite(select):
        with duckdb.connect() as con:
            con.execute(f"CREATE TABLE t AS SELECT {select} FROM read_parquet('{snap}/lessons.parquet')")
            con.execute(f"COPY t TO '{snap}/lessons.parquet' (FORMAT parquet)")

    rewrite("*, 1 AS new_column")
    assert main([str(snap)]) == 0
    rewrite("* EXCLUDE (superseded_by)")
    assert main([str(snap)]) == 1
    assert "superseded_by" in capsys.readouterr().err


def test_save_db_can_be_opened_later_and_is_not_overwritten(snap, tmp_path, capsys):
    target = tmp_path / "out.duckdb"
    assert main([str(snap), "--save-db", str(target)]) == 0
    with duckdb.connect(str(target), read_only=True) as con:
        assert con.execute("SELECT count(*) FROM v_team_roi").fetchone()[0] > 0
    assert main([str(snap), "--save-db", str(target)]) == 1
    assert "already exists" in capsys.readouterr().err


def test_failed_load_leaves_no_database_behind(snap, tmp_path):
    target = tmp_path / "out.duckdb"
    assert main([str(snap), "--lesson-time-unit", "ms", "--save-db", str(target)]) == 1
    assert not target.exists()
