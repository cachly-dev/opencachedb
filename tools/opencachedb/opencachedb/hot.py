"""Follow the write-ahead log of opencachedb-ingest from another process.

Confirmed batches are readable here before they reach a Parquet file. The format is described in
`cortex-rs/crates/opencachedb-ingest/src/wal.rs`; this module only reads.

The log is shared by all tenants. `Tail` looks at frame headers only, and `read` decodes a frame after checking that it
belongs to the tenant who asks. SQL never sees the log.
"""

from __future__ import annotations

import os
import re
import struct
import threading
import time
import zlib
from pathlib import Path
from typing import Any, NamedTuple

from .crc32c import crc32c

WAL_DIR = ".wal"
ROWS, ERASE, END = 1, 2, 3
_MARK = struct.Struct("<QQI")
_SEGMENT = struct.Struct("<8sQII")
_FRAME = struct.Struct("<IIQIIHBBI")
_MAGIC = 0x4644434F
# Versions 1 and 2 hold Arrow IPC messages, and version 1 used CRC-32/IEEE. The engine no longer writes them, but a log
# from before the update may still be there.
_COLUMNAR = b"OCDBWAL3"
_SUMS = {_COLUMNAR: crc32c, b"OCDBWAL2": crc32c, b"OCDBWAL1": zlib.crc32}
# The columns of version 3, as every segment names them; `?` may be missing. Described in
# `cortex-rs/crates/opencachedb-ingest/src/columns.rs`.
_LAYOUT = ("ts_ms i64,event str,query_hash str?,hit bool?,latency_us u64?,cost_tokens u64?,lesson_row_id u64?,"
           "injected_tokens u64?,prevented_tokens u64?,prevented_error bool?")
_COLUMNS = struct.Struct("<IIII")
_MAX_NAME = 128  # Longest tenant id.
_NAME = re.compile(r"([0-9a-f]{16})\.wal")


def _columns(raw: Any, rows: int) -> Any:
    """An Arrow batch over the bytes in `raw`, without a copy. Lengths are checked here; the caller has to validate the
    contents, because offsets and text are taken as they are."""
    import pyarrow as pa
    types = {"i64": pa.int64(), "u64": pa.uint64(), "bool": pa.bool_(), "str": pa.string()}
    if raw.size < _COLUMNS.size:
        raise pa.ArrowInvalid("too short")
    masks, *texts, zero = _COLUMNS.unpack(raw.slice(0, _COLUMNS.size))
    at, columns, names = _COLUMNS.size, [], []

    def take(size: int) -> Any:
        nonlocal at
        start, at = at, at + -(-size // 8) * 8
        if at > raw.size:
            raise pa.ArrowInvalid("a column ends behind the batch")
        return raw.slice(start, size)

    for i, column in enumerate(_LAYOUT.split(",")):
        name, kind = column.rstrip("?").split(" ")
        buffers = [take(-(-rows // 8)) if masks >> i & 1 else None]
        if buffers[0] is not None and not column.endswith("?"):
            raise pa.ArrowInvalid(f"{name} must not have gaps")
        if kind == "str":
            buffers += [take(4 * (rows + 1)), take(texts.pop(0))]
        else:
            buffers.append(take(-(-rows // 8) if kind == "bool" else 8 * rows))
        names.append(name)
        columns.append(pa.Array.from_buffers(types[kind], rows, buffers))
    if at != raw.size or zero or masks >> len(names):
        raise pa.ArrowInvalid("not a batch of this version")
    return pa.RecordBatch.from_arrays(columns, names)


class Segment:
    """An open log segment. The file may be renamed and overwritten at any time; every read checks for that."""

    def __init__(self, path: Path, nr: int) -> None:
        self.nr = nr
        self.file = open(path, "rb", buffering=0, opener=lambda p, f: os.open(p, f | os.O_NOFOLLOW))
        head = self.pread(_SEGMENT.size, 0)
        magic, found, length, crc = _SEGMENT.unpack(head) if len(head) == _SEGMENT.size else (b"", 0, 0, 0)
        self.schema_bytes = self.pread(length, _SEGMENT.size)
        self.sum = _SUMS.get(magic)
        if self.sum is None or found != nr or self.sum(self.schema_bytes, self.sum(head[8:20])) != crc:
            raise FileNotFoundError(path)  # Overwritten since we listed it.
        self.columnar = magic == _COLUMNAR
        if self.columnar and self.schema_bytes != _LAYOUT.encode():
            raise OSError(f"{path} holds columns this version does not know")
        self.pos = -(-(_SEGMENT.size + length) // 64) * 64
        self.ended = False
        self._schema: Any = None

    def pread(self, size: int, at: int) -> bytes:
        return os.pread(self.file.fileno(), size, at)

    @property
    def schema(self) -> Any:
        if self._schema is None:
            import pyarrow as pa
            self._schema = pa.ipc.read_schema(pa.py_buffer(self.schema_bytes))
        return self._schema


class Frame(NamedTuple):
    segment: Segment
    kind: int
    tenant: str
    at: int  # Position of the tenant name; the payload follows.
    size: int
    payload: int  # Offset of the payload from `at`.
    crc: int
    rows: int

    def read(self, tenant: str) -> Any | None:
        """The rows as an Arrow batch, or None if the segment has been reused in the meantime."""
        import pyarrow as pa
        raw = self.segment.pread(self.size, self.at)
        if len(raw) != self.size or self.segment.sum(raw) != self.crc:
            return None
        # Not an assert: this check must survive `python -O`.
        if self.tenant != tenant or raw[:len(tenant)] != tenant.encode() or any(raw[len(tenant):self.payload]):
            raise PermissionError("frame of another tenant")
        body = pa.py_buffer(raw).slice(self.payload)
        if self.segment.columnar:
            return _columns(body, self.rows)
        return pa.ipc.read_record_batch(body, self.segment.schema)


class Tail:
    """Index of the confirmed frames still in the log. One per data folder and process is enough; thread-safe."""

    def __init__(self, root: Path) -> None:
        self.dir = root / WAL_DIR
        self.active = False  # Stays true once there is a log, also while another thread starts over.
        self.epoch = 0  # Grows when frames were missed. Whoever follows must start over.
        self._mark_file: Any = None
        self._mark = b""
        self._now: Segment | None = None
        self._open: dict[int, Segment] = {}
        self._frames: dict[str, list[Frame]] = {}
        self._dropped: dict[str, int] = {}  # Frames already removed from the front, per tenant.
        self._lock = threading.Lock()

    def count(self, tenant: str) -> int:
        return self._dropped.get(tenant, 0) + len(self._frames.get(tenant, ()))

    def since(self, tenant: str, seen: int) -> tuple[int, int, list[Frame] | None]:
        """(epoch, count, frames after `seen`); None instead of frames if some of them are gone."""
        with self._lock:
            skip = seen - self._dropped.get(tenant, 0)
            frames = self._frames.get(tenant, [])
            return self.epoch, self.count(tenant), None if skip < 0 else frames[skip:]

    def all(self, tenant: str) -> tuple[int, int, list[Frame]]:
        """(epoch, count, every frame still in the log)."""
        with self._lock:
            return self.epoch, self.count(tenant), list(self._frames.get(tenant, ()))

    def advance(self) -> None:
        """Take in everything confirmed so far. Costs one small read if nothing is new."""
        mf = self._mark_file
        if mf is None:
            with self._lock:
                mf = self._mark_file
                if mf is None:
                    if self.dir.is_symlink():
                        raise PermissionError(f"symbolic link: {self.dir}")
                    try:
                        mf = open(self.dir / "durable", "rb", buffering=0,
                                  opener=lambda p, f: os.open(p, f | os.O_NOFOLLOW))
                    except FileNotFoundError:
                        return  # Nobody has written through the log yet.
                    self._mark_file = mf
        mark = os.pread(mf.fileno(), _MARK.size, 0)
        if mark == self._mark:
            return
        with self._lock:
            for attempt in range(100):
                if attempt > 10:
                    time.sleep(0.001)  # The writer is busy replacing segments; do not race it at full speed.
                # Read again under the lock: another thread may have moved on.
                mark = os.pread(mf.fileno(), _MARK.size, 0)
                if len(mark) == _MARK.size and _MARK.unpack(mark)[2] in [f(mark[:16]) for f in _SUMS.values()]:
                    if mark == self._mark or self._walk(*_MARK.unpack(mark)[:2]):
                        self._mark = mark
                        return
            raise OSError(f"cannot follow the log in {self.dir}")

    def _numbers(self) -> list[int]:
        # Exact names only: a stray "backup.wal" must not stop the readers of all tenants.
        return sorted(int(m[1], 16) for p in self.dir.iterdir() if (m := _NAME.fullmatch(p.name)))

    def _restart(self) -> bool:
        self.epoch += 1
        self._now, self._open, self._frames, self._dropped = None, {}, {}, {}
        return False

    def _walk(self, last: int, end: int) -> bool:
        """Index up to position `end` of segment `last`. False: something vanished, try again."""
        try:
            if self._now is None:
                first = self._numbers()
                if not first:
                    return False
                self.epoch += 1
                self._now = self._open[first[0]] = Segment(self.dir / f"{first[0]:016x}.wal", first[0])
                self.active = True
            moved = self._now.nr != last
            while self._scan(self._now, end if self._now.nr == last else None):
                nr = self._now.nr + 1
                self._now = self._open[nr] = Segment(self.dir / f"{nr:016x}.wal", nr)
            if self._now.nr != last or self._now.pos < end:
                return self._restart()
        except FileNotFoundError:
            return self._restart()
        if moved:
            self._forget(set(self._numbers()))
        return True

    def _scan(self, s: Segment, end: int | None) -> bool:
        """Read headers from where we stopped. True: the segment is complete and the next one follows."""
        while not s.ended and (end is None or s.pos < end):
            # Header and name in one read: between two, the segment could be reused and the name be a foreign one.
            raw = s.pread(_FRAME.size + _MAX_NAME, s.pos)
            head = raw[:_FRAME.size]
            if len(head) < _FRAME.size:
                return False
            magic, crc, nr, size, rows, name_len, kind, _, body_crc = _FRAME.unpack(head)
            if magic != _MAGIC or nr != s.nr or s.sum(head[8:]) != crc:
                return False
            at, padded = s.pos + _FRAME.size, -(-name_len // 8) * 8
            s.pos = at + padded + size
            if kind == END:
                # Maybe the next segment is not confirmed yet. Then the next call goes on from here.
                s.ended = True
                break
            tenant = raw[_FRAME.size:_FRAME.size + name_len].decode("ascii", "replace")
            self._frames.setdefault(tenant, []).append(
                Frame(s, kind, tenant, at, padded + size, padded, body_crc, rows))
        return s.ended and end is None

    def _forget(self, alive: set[int]) -> None:
        """Drop the index of segments that have become Parquet files."""
        gone = {nr for nr in self._open if nr not in alive}
        if not gone:
            return
        for nr in gone:
            del self._open[nr]
        for tenant, frames in self._frames.items():
            n = sum(f.segment.nr in gone for f in frames)
            if n:
                self._frames[tenant] = frames[n:]
                self._dropped[tenant] = self._dropped.get(tenant, 0) + n
