"""A second, independent writer of the log format in cortex-rs/crates/opencachedb-ingest/src/wal.rs.

Written from the description, not from the Rust code, so that a mistake shared by writer and reader stands out.
"""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

import duckdb
import pyarrow as pa

from opencachedb.crc32c import crc32c

SCHEMA = pa.schema([
    pa.field("ts_ms", pa.int64(), nullable=False), pa.field("event", pa.string(), nullable=False),
    ("query_hash", pa.string()), ("hit", pa.bool_()), ("latency_us", pa.uint64()), ("cost_tokens", pa.uint64()),
    ("lesson_row_id", pa.uint64()), ("injected_tokens", pa.uint64()), ("prevented_tokens", pa.uint64()),
    ("prevented_error", pa.bool_())])


def rows(marker: str, n: int = 100) -> pa.RecordBatch:
    columns = {"ts_ms": range(n), "event": ["query"] * n, "query_hash": [marker] * n}
    return pa.RecordBatch.from_arrays([pa.array(columns.get(f.name, [None] * n), f.type) for f in SCHEMA],
                                      schema=SCHEMA)


LAYOUT = (b"ts_ms i64,event str,query_hash str?,hit bool?,latency_us u64?,cost_tokens u64?,lesson_row_id u64?,"
          b"injected_tokens u64?,prevented_tokens u64?,prevented_error bool?")


def bits(values: list[bool]) -> bytes:
    out = bytearray(-(-len(values) // 8))
    for i, v in enumerate(values):
        out[i // 8] |= v << i % 8
    return bytes(out)


def columnar(batch: pa.RecordBatch) -> bytes:
    """The payload of version 3, built value by value."""
    masks, texts, body = 0, [], b""

    def put(b: bytes) -> None:
        nonlocal body
        body += b + b"\0" * (-len(b) % 8)

    for i, field in enumerate(SCHEMA):
        values = batch[i].to_pylist()
        if None in values:
            masks |= 1 << i
            put(bits([v is not None for v in values]))
        if field.type == pa.string():
            raw, ends = [(v or "").encode() for v in values], [0]
            for r in raw:
                ends.append(ends[-1] + len(r))
            texts.append(ends[-1])
            put(struct.pack(f"<{len(ends)}i", *ends))
            put(b"".join(raw))
        elif field.type == pa.bool_():
            put(bits([bool(v) for v in values]))
        else:
            put(struct.pack(f"<{len(values)}{'q' if field.type == pa.int64() else 'Q'}", *(v or 0 for v in values)))
    return struct.pack("<IIII", masks, *texts, 0) + body


class LogWriter:
    """Versions 1 and 2 hold Arrow IPC messages; version 1 is the format before CRC32C."""

    def __init__(self, root: Path, version: int = 3) -> None:
        self.version, self.sum = version, zlib.crc32 if version == 1 else crc32c
        self.root, self.dir, self.nr = root, root / ".wal", 0
        self.dir.mkdir(parents=True, exist_ok=True)
        self.begin()

    def path(self, nr: int) -> Path:
        return self.dir / f"{nr:016x}.wal"

    def begin(self, reuse: Path | None = None) -> None:
        self.nr += 1
        schema = LAYOUT if self.version == 3 else SCHEMA.serialize().to_pybytes()
        head = struct.pack("<QI", self.nr, len(schema))
        blob = b"OCDBWAL%d" % self.version + head + struct.pack("<I", self.sum(head + schema)) + schema
        blob += b"\0" * (-len(blob) % 64)
        if reuse:  # Overwrite in place, as the engine does.
            with open(reuse, "r+b") as f:
                f.write(blob)
            reuse.rename(self.path(self.nr))
        else:
            self.path(self.nr).write_bytes(blob + b"\0" * 100_000)
        self.pos = len(blob)
        self.confirm()

    def frame(self, tenant: str, payload: bytes, n: int, kind: int) -> bytes:
        name = tenant.encode()
        rest = name + b"\0" * (-len(name) % 8) + payload
        head = struct.pack("<QIIHBBI", self.nr, len(payload), n, len(name), kind, 0, self.sum(rest))
        return struct.pack("<II", 0x4644434F, self.sum(head)) + head + rest

    def write(self, blob: bytes, confirm: bool = True) -> None:
        with open(self.path(self.nr), "r+b") as f:
            f.seek(self.pos)
            f.write(blob)
        self.pos += len(blob)
        if confirm:
            self.confirm()

    def add(self, tenant: str, batch: pa.RecordBatch, confirm: bool = True) -> None:
        payload = columnar(batch) if self.version == 3 else batch.serialize().to_pybytes()
        self.write(self.frame(tenant, payload, batch.num_rows, 1), confirm)

    def erase(self, tenant: str) -> None:
        self.write(self.frame(tenant, b"", 0, 2))

    def confirm(self) -> None:
        mark = struct.pack("<QQ", self.nr, self.pos)
        path = self.dir / "durable"
        with open(path, "r+b" if path.exists() else "wb") as f:
            f.write(mark + struct.pack("<I", self.sum(mark)))

    def rotate(self, reuse: Path | None = None) -> int:
        self.write(self.frame("", b"", 0, 3))
        self.begin(reuse)
        return self.nr - 1

    def file(self, tenant: str, lo: int, hi: int, batches: list[pa.RecordBatch]) -> Path:
        """What the engine writes for the segments lo to hi."""
        folder = self.root / tenant / "usage_events"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"s{lo:016x}-{hi:016x}.parquet"
        with duckdb.connect() as con:
            con.register("t", pa.Table.from_batches(batches))
            con.execute(f"COPY (SELECT '{tenant}' AS tenant_id, * FROM t) TO '{path}.tmp' (FORMAT parquet)")
        Path(f"{path}.tmp").rename(path)
        return path
