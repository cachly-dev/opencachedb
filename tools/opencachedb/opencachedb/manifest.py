"""Check a snapshot against its manifest, offline.

Checksums reveal damage and accidental changes. Someone who replaces both the data and the manifest
goes unnoticed; that would need a signature.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import duckdb

from .crc32c import crc32c
from .guard import exact

MANIFEST = "opencachedb.manifest.json"
# A Parquet file must not make DuckDB fetch an extension from the internet.
OFFLINE = {"autoinstall_known_extensions": "false", "autoload_known_extensions": "false"}
MAX_MANIFEST_BYTES = 1 << 20  # A real one has a few hundred.
FORMAT_VERSION = 2
# Version 1 is the same without a checksum over the manifest itself.
READABLE = (1, FORMAT_VERSION)
_SEAL = b'"crc32c": "'
# The exporter writes only the sources it was given, so any of these can be missing. Each lives in
# <table>.parquet; other paths are refused: a foreign manifest must not make us read arbitrary files.
# usage_events is not exported yet, see sql/00_schema.sql.
TABLES = ("lessons", "temporal_edges", "claims_and_reputation", "cache_telemetry", "usage_events")

MAX_MS = 253402300799999  # end of the year 9999


class ManifestError(Exception):
    def __init__(self, errors: list[str]) -> None:
        super().__init__("; ".join(errors))
        self.errors = errors


@dataclass(frozen=True)
class Manifest:
    tenant_id: str
    created_at_ms: int
    files: dict[str, dict[str, Any]] = field(default_factory=dict)  # by table


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _crc_of(raw: bytes) -> tuple[str, str] | None:
    """(found, computed) for the last "crc32c" in the file; it was computed with eight zeros in its place."""
    at = raw.rfind(_SEAL) + len(_SEAL)
    if at < len(_SEAL) or raw[at + 8:at + 9] != b'"':
        return None
    return raw[at:at + 8].decode("ascii", "replace"), f"{crc32c(raw[:at] + b'0' * 8 + raw[at + 8:]):08x}"


def seal(manifest: dict[str, Any]) -> bytes:
    """The manifest as bytes, with its own CRC32C as the last field."""
    raw = json.dumps({**manifest, "crc32c": "0" * 8}, indent=2).encode() + b"\n"
    at = raw.rfind(_SEAL) + len(_SEAL)
    return raw[:at] + f"{crc32c(raw):08x}".encode() + raw[at + 8:]


def _is_count(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v >= 0


def _check_shape(m: Any) -> list[str]:
    if not isinstance(m, dict):
        return [f"{MANIFEST} is not a JSON object"]
    version = m.get("format_version")
    if version not in READABLE or isinstance(version, bool):
        return [f"unknown format_version {version!r}, expected {FORMAT_VERSION}"]
    if "crc32c" not in m and version != 1:
        return ["manifest field 'crc32c' is missing"]
    errors = []
    if not (isinstance(m.get("tenant_id"), str) and m["tenant_id"].strip()):
        errors.append("manifest field 'tenant_id' is missing or empty")
    if not (_is_count(m.get("created_at_ms")) and m["created_at_ms"] <= MAX_MS):
        errors.append("manifest field 'created_at_ms' is not a valid time")
    if not (isinstance(m.get("files"), list) and m["files"]):
        return [*errors, "manifest field 'files' is missing or empty"]
    seen = set()
    for e in m["files"]:
        table = e.get("table") if isinstance(e, dict) else None
        if table not in TABLES:
            errors.append(f"table {table!r} is not known")
            continue
        if table in seen:
            errors.append(f"table {table} is listed twice")
        seen.add(table)
        if e.get("path") != f"{table}.parquet":
            errors.append(f"path {e.get('path')!r} is not allowed for table {table}")
        if not (_is_count(e.get("bytes")) and _is_count(e.get("rows"))
                and isinstance(e.get("sha256"), str) and re.fullmatch(r"[0-9a-f]{64}", e["sha256"])):
            errors.append(f"manifest entry for {table} is incomplete or invalid")
    return errors


def load(root: Path) -> Manifest:
    """Read the manifest and check its shape, not the files."""
    path = root / MANIFEST
    try:
        if path.is_symlink():
            raise OSError("symbolic link")
        if path.exists() and not path.is_file():
            raise OSError("not a regular file")
        with path.open("rb") as f:
            raw = f.read(MAX_MANIFEST_BYTES + 1)
        if len(raw) > MAX_MANIFEST_BYTES:
            raise ManifestError([f"{MANIFEST} is larger than {MAX_MANIFEST_BYTES} bytes"])
        m = json.loads(raw.decode("utf-8"))
    except OSError as e:
        raise ManifestError([f"{MANIFEST} is not readable: {e.strerror or e}"]) from None
    except (ValueError, RecursionError):  # Thousands of nested brackets end in the latter.
        raise ManifestError([f"{MANIFEST} is not valid JSON"]) from None
    if isinstance(m, dict) and "crc32c" in m:
        crc = _crc_of(raw)
        if crc is None or crc[0] != crc[1]:
            raise ManifestError([f"{MANIFEST}: CRC32C does not match, the manifest is damaged"])
    if errors := _check_shape(m):
        raise ManifestError(errors)
    return Manifest(m["tenant_id"], m["created_at_ms"], {e["table"]: e for e in m["files"]})


def is_regular(path: Path) -> bool:
    return not path.is_symlink() and path.is_file()


def _check_file(root: Path, entry: dict[str, Any], tenant: str) -> list[str]:
    name, path = entry["path"], root / entry["path"]
    if not is_regular(path):
        return [f"{name} is missing or not a regular file"]
    size = path.stat().st_size
    if size != entry["bytes"]:
        return [f"{name}: {size} bytes, manifest says {entry['bytes']}"]
    if sha256(path) != entry["sha256"]:
        return [f"{name}: SHA-256 does not match"]
    try:
        with duckdb.connect(config=OFFLINE) as con:
            rows, foreign = con.execute(
                # hive_partitioning would let a folder called tenant_id=x vouch for foreign rows.
                "SELECT count(*), count(*) FILTER (tenant_id IS DISTINCT FROM ?) "
                "FROM read_parquet(?, hive_partitioning = false)",
                [tenant, exact(path)],
            ).fetchone()
    except duckdb.Error as e:
        return [f"{name} is not readable as Parquet: {str(e).splitlines()[0]}"]
    errors = []
    if rows != entry["rows"]:
        errors.append(f"{name}: {rows} rows, manifest says {entry['rows']}")
    if foreign:
        errors.append(f"{name}: {foreign} rows do not belong to tenant {tenant!r}")
    return errors


def verify(root: Path) -> Manifest:
    """Check every listed file. Nothing is read before the whole manifest is valid."""
    m = load(root)
    if errors := [msg for e in m.files.values() for msg in _check_file(root, e, m.tenant_id)]:
        raise ManifestError(errors)
    return m
