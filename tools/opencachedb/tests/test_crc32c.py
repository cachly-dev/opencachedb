import random
import time

import pytest

from opencachedb.crc32c import _loop, crc32c


@pytest.mark.parametrize(("data", "want"), [  # RFC 3720, B.4, and the usual check value.
    (b"", 0), (b"123456789", 0xE3069283), (b"\0" * 32, 0x8A9136AA), (b"\xff" * 32, 0x62A8AB43),
    (bytes(range(32)), 0x46DD794E), (bytes(range(31, -1, -1)), 0x113FDB5C)])
def test_known_values(data, want):
    assert crc32c(data) == want


def test_lanes_agree_with_the_plain_loop():
    rng = random.Random(7)
    for n in [2047, 2048, 2049, 4096, 9973, 65_536, 300_001]:
        data = rng.randbytes(n)
        plain = _loop(0xFFFFFFFF, data) ^ 0xFFFFFFFF
        assert crc32c(data) == plain, n
        for cut in (1, 2048, n - 1):
            assert crc32c(data[cut:], crc32c(data[:cut])) == plain


def test_a_large_batch_does_not_take_seconds():
    data = random.Random(1).randbytes(8 << 20)
    crc32c(data)
    start = time.perf_counter()
    crc32c(data)
    assert time.perf_counter() - start < 1.0
