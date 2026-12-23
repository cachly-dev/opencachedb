"""CRC32C (Castagnoli), the checksum of the write-ahead log and of snapshot metadata.

The standard library has only CRC-32/IEEE. A byte-at-a-time loop in Python would need seconds for a large batch, so long
inputs are cut into equal lanes that advance together: `bytes.translate` is the table lookup for all lanes at once, and
XOR works on one long integer. Afterwards the lanes are joined with the matrix for "append n zero bytes".
"""

from __future__ import annotations

from functools import lru_cache

_POLY = 0x82F63B78


def _table() -> list[int]:
    table = []
    for i in range(256):
        for _ in range(8):
            i = i >> 1 ^ (_POLY if i & 1 else 0)
        table.append(i)
    return table


_TABLE = _table()
_PLANES = [bytes(v >> shift & 255 for v in _TABLE) for shift in (0, 8, 16, 24)]
_LANES_FROM = 2048  # Below this the plain loop is faster.


def _loop(state: int, data: bytes) -> int:
    for b in data:
        state = _TABLE[(state ^ b) & 255] ^ state >> 8
    return state


def _times(matrix: list[int], v: int) -> int:
    out = 0
    for column in matrix:
        if v & 1:
            out ^= column
        v >>= 1
    return out


@lru_cache(maxsize=64)
def _zeros(n: int) -> list[list[int]]:
    """Four tables, one per byte of the state: what the state becomes after n zero bytes."""
    result = [1 << i for i in range(32)]
    step = [_loop(1 << i, b"\0") for i in range(32)]
    while n:
        if n & 1:
            result = [_times(step, c) for c in result]
        step = [_times(step, c) for c in step]
        n >>= 1
    return [[_times(result, b << shift) for b in range(256)] for shift in (0, 8, 16, 24)]


def _lanes(state: int, data: bytes) -> int:
    lanes = max(64, min(8192, int(len(data) ** 0.5) * 2))
    size = len(data) // lanes
    cut = lanes * size
    # The state of lane i is byte i of each plane, lowest byte first. Only the first lane starts with `state`.
    planes = [bytes([state >> shift & 255]) + bytes(lanes - 1) for shift in (0, 8, 16, 24)]
    number = int.from_bytes
    for at in range(size):
        index = (number(planes[0], "little") ^ number(data[at:cut:size], "little")).to_bytes(lanes, "little")
        planes = [(number(index.translate(_PLANES[k]), "little") ^ (number(planes[k + 1], "little") if k < 3 else 0))
                  .to_bytes(lanes, "little") for k in range(4)]
    a, b, c, d = _zeros(size)
    out = 0
    for p, q, r, s in zip(*planes):
        out = a[out & 255] ^ b[out >> 8 & 255] ^ c[out >> 16 & 255] ^ d[out >> 24] ^ (p | q << 8 | r << 16 | s << 24)
    return _loop(out, data[cut:])


def crc32c(data: bytes, crc: int = 0) -> int:
    """Checksum of `data`, continuing from `crc` like `zlib.crc32`."""
    data = bytes(data)
    state = crc ^ 0xFFFFFFFF
    return (_loop if len(data) < _LANES_FROM else _lanes)(state, data) ^ 0xFFFFFFFF
