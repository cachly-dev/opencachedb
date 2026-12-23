"""What this machine can do at most, measured without any database.

    python limits.py [folder]
"""

from __future__ import annotations

import json
import mmap
import os
import random
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
from common import run_threads


def _aligned(size: int) -> mmap.mmap:
    m = mmap.mmap(-1, size)
    m.write(os.urandom(size))
    return m


def _loop(seconds: float, threads: int, make) -> tuple[float, list[float]]:
    """(operations per second, latencies in ms)"""
    counts, lat = [], []
    lock = threading.Lock()
    start = time.perf_counter()

    def work(i: int) -> None:
        op, own = make(i), []
        while time.perf_counter() - start < seconds:
            t0 = time.perf_counter()
            op()
            own.append((time.perf_counter() - t0) * 1e3)
        with lock:
            counts.append(len(own))
            lat.extend(own)

    run_threads(threads, work)
    return sum(counts) / (time.perf_counter() - start), lat


def disk(folder: Path, seconds: float = 2.0) -> dict:
    size, out, files = 512 << 20, {}, []
    path = folder / "probe"
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_DIRECT)
    big = _aligned(1 << 20)
    try:
        for i in range(size >> 20):  # Fill first: overwriting is what a database does in the long run.
            os.pwrite(fd, big, i << 20)
        os.fsync(fd)

        def seq(write: bool):
            def make(i: int):
                buf, pos = _aligned(1 << 20), [i * (size // 4)]

                def op() -> None:
                    at = pos[0] % size
                    os.pwrite(fd, buf, at) if write else os.preadv(fd, [buf], at)
                    pos[0] += 1 << 20
                return op
            return make

        out["seq_write_bytes_per_s"] = _loop(seconds, 4, seq(True))[0] * (1 << 20)
        out["seq_read_bytes_per_s"] = _loop(seconds, 4, seq(False))[0] * (1 << 20)

        def rand(i: int):
            buf, rng = _aligned(4096), random.Random(i)
            return lambda: os.preadv(fd, [buf], rng.randrange(size // 4096) * 4096)

        out["random_read_4k_per_s"] = _loop(seconds, 32, rand)[0]
        out["random_read_4k_ms"] = statistics.median(_loop(seconds, 1, rand)[1])

        def commit(block: int, append: bool):
            def make(i: int):
                f = os.open(folder / f"probe-{block}-{append}-{i}", os.O_RDWR | os.O_CREAT)
                files.append(f)
                buf, n = os.urandom(block), [0]
                if not append:
                    os.pwrite(f, bytes(256 * block), 0)
                    os.fsync(f)

                def op() -> None:
                    os.pwrite(f, buf, (n[0] if append else n[0] % 256) * block)
                    os.fdatasync(f)
                    n[0] += 1
                return op
            return make

        for block in (4096, 65536):
            kb = f"{block // 1024}k"
            out[f"fdatasync_append_{kb}_ms"] = statistics.median(_loop(seconds, 1, commit(block, True))[1])
            out[f"fdatasync_overwrite_{kb}_ms"] = statistics.median(_loop(seconds, 1, commit(block, False))[1])
            out[f"fdatasync_overwrite_{kb}_4_threads_per_s"] = _loop(seconds, 4, commit(block, False))[0]
    finally:
        for f in [fd, *files]:
            os.close(f)
        for f in folder.glob("probe*"):
            f.unlink()
    return out


def memory(seconds: float = 1.0) -> dict:
    n = 64 << 20  # 512 MiB per thread would be slow to fill; 128 MiB exceeds the private caches many times over.
    arrays = [np.random.default_rng(i).random(n // 8 * 2) for i in range(4)]
    targets = [np.empty_like(a) for a in arrays]
    out = {}
    for threads in (1, 4):
        ops = _loop(seconds, threads, lambda i: lambda: arrays[i].sum())[0]
        out[f"read_bytes_per_s_{threads}"] = ops * arrays[0].nbytes
        ops = _loop(seconds, threads, lambda i: lambda: np.copyto(targets[i], arrays[i]))[0]
        out[f"copy_bytes_per_s_{threads}"] = ops * arrays[0].nbytes
    return {f"memory_{k}": v for k, v in out.items()}


def socket_round_trip() -> dict:
    """Two processes, one byte each way: the least a client-server database can cost per request."""
    a, b = socket.socketpair(socket.AF_UNIX)
    echo = ("import socket, sys\ns = socket.socket(fileno=int(sys.argv[1]))\n"
            "while data := s.recv(1): s.send(data)")
    child = subprocess.Popen([sys.executable, "-c", echo, str(b.fileno())], pass_fds=[b.fileno()])
    b.close()
    times = []
    for _ in range(20_000):
        t0 = time.perf_counter()
        a.send(b"x")
        a.recv(1)
        times.append((time.perf_counter() - t0) * 1e3)
    a.close()
    child.wait()
    return {"socket_round_trip_ms": statistics.median(times)}


def probe(folder: Path) -> dict:
    return {**socket_round_trip(), **disk(folder), **memory()}


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir=sys.argv[1] if len(sys.argv) > 1 else None) as tmp:
        print(json.dumps(probe(Path(tmp)), indent=2))
