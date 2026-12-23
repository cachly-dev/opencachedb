"""Open readers while the real Rust engine writes, erases, merges, dies by SIGKILL and starts again.

Longer: OCDB_CHAOS_ROUNDS=60 python -m pytest -s tests/test_chaos.py
"""

from __future__ import annotations

import gc
import os
import random
import subprocess
import threading
import time
from collections import defaultdict
from pathlib import Path

import pytest
from logwriter import LogWriter, rows

from opencachedb.scope import ScopePool, TenantScope, UnknownTenant

VICTIM = Path(__file__).resolve().parents[3] / "cortex-rs/target/release/examples/ocdb-chaos"
ROWS, TENANTS = 40, 24
SLACK = 20_000  # Lines the log may lag behind what a query already sees.


class Log:
    """What the victim reported, across all its lives. A line number is a point in time."""

    def __init__(self) -> None:
        self.now, self.sent, self.acked, self.erases = 0, {}, defaultdict(set), defaultdict(list)

    def follow(self, out) -> None:
        for line in out:
            what, _, nr = line.rstrip("\n").rstrip(".").partition(" ")
            if not line.endswith(".\n"):
                continue
            self.now += 1
            if what == "S":
                self.sent[int(nr)] = self.now
            elif what == "A":
                self.acked[int(nr) % TENANTS].add(int(nr))
            elif what == "e":
                self.erases[int(nr)].append([self.now, None])
            elif what == "E":
                next(e for e in self.erases[int(nr)] if e[1] is None)[1] = self.now
        for e in (e for es in self.erases.values() for e in es if e[1] is None):
            e[1] = self.now + 1  # Cut off; the next start of the engine finishes it.


@pytest.mark.skipif(not VICTIM.exists(), reason="cargo build --release -p opencachedb-ingest --example ocdb-chaos")
def test_open_readers_survive_kills_erases_and_merges(tmp_path: Path) -> None:
    rounds, seed = int(os.environ.get("OCDB_CHAOS_ROUNDS", 8)), random.randrange(1 << 32)
    print(f"seed {seed}")
    rng, root, log = random.Random(seed), tmp_path / "data", Log()
    root.mkdir()
    done, errors, queries = threading.Event(), [], [0]
    seen: list[tuple[int, set[int], int]] = []

    def read(pool: ScopePool, seed: int) -> None:
        mine = random.Random(seed)
        while not done.is_set():
            t = mine.randrange(TENANTS)
            expected = log.acked[t].copy()
            try:
                scope = pool.scope(f"t{t}")
                got = scope.query("SELECT ts_ms // ?, count(*), count(DISTINCT ts_ms) FROM usage_events GROUP BY 1",
                                  [ROWS]).rows if scope.tables else []
            except UnknownTenant:
                got = []
            except BaseException as e:  # noqa: BLE001 - reported below
                errors.append(e)
                return
            if bad := [r for r in got if r[0] % TENANTS != t or r[1:] != (ROWS, ROWS)]:
                errors.append(AssertionError(f"t{t}: foreign, half or doubled batches {bad[:5]}"))
                return
            queries[0] += 1
            if missing := expected - {r[0] for r in got}:
                seen.append((t, missing, log.now + SLACK))

    with ScopePool(root, interval=0.05) as pool:
        readers = [threading.Thread(target=read, args=(pool, seed + i)) for i in range(4)]
        for r in readers:
            r.start()
        for i in range(rounds):
            victim = subprocess.Popen([VICTIM, root, str((i + 1) * 10_000_000), str(TENANTS), "8", "2", "60000"],
                                      stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            follower = threading.Thread(target=log.follow, args=(victim.stdout,))
            follower.start()
            time.sleep(rng.uniform(0.02, 1.2))
            assert victim.poll() is None, victim.stderr.read()
            victim.kill()
            victim.wait()
            follower.join()
            victim.stdout.close(), victim.stderr.close()
        done.set()
        for r in readers:
            r.join()
    assert not errors, errors
    for t, missing, until in seen:
        for nr in missing:
            assert any(end > log.sent[nr] and start < until for start, end in log.erases[t]), \
                f"confirmed batch {nr} was not visible"
    print(f"{rounds} kills, {queries[0]} queries, {sum(map(len, log.acked.values()))} confirmed batches, "
          f"{sum(map(len, log.erases.values()))} erases")
    assert queries[0] and log.now


def _rss_kib() -> int:
    return next(int(x.split()[1]) for x in open("/proc/self/status") if x.startswith("VmRSS:"))


@pytest.mark.skipif(not Path("/proc/self/fd").exists(), reason="needs /proc")
def test_following_the_log_leaks_no_descriptors_and_no_memory(tmp_path: Path) -> None:
    """Segments come and go, scopes rebuild. Longer: OCDB_SOAK_CYCLES=50000."""
    cycles = int(os.environ.get("OCDB_SOAK_CYCLES", 1500))
    log, marks = LogWriter(tmp_path / "data"), []
    batch = rows("x", 5)
    log.erase("stays")
    with TenantScope(log.root, "stays", threads=1) as s:
        for i in range(cycles):
            log.add("stays", batch)
            assert s.query("SELECT count(*) FROM usage_events").rows[0][0] == (i % 50 + 1) * 5
            if i % 50 == 49:
                log.erase("stays")
                old = log.path(log.rotate())
                assert s.query("SELECT count(*) FROM usage_events").rows == [(0,)]
                old.unlink()
            if (i + 1) % (cycles // 10) == 0:
                gc.collect()
                marks.append((_rss_kib(), len(os.listdir("/proc/self/fd"))))
    print(marks)
    assert marks[-1][1] <= marks[2][1] + 4, f"descriptors grow: {marks}"
    assert marks[-1][0] < marks[2][0] + 48 * 1024, f"memory grows: {marks}"
