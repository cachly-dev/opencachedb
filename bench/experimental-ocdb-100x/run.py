#!/usr/bin/env python3
"""Head-to-head runs of ocdb-x100-bench: fresh store per run, rotating order, medians.

    cargo build --release -p opencachedb-x100 --example ocdb-x100-bench --features experimental-ocdb-100x   # in cortex-rs
    python3 run.py --out results/x.jsonl --rounds 5 --seconds 5 "hot - a 4 64" "mesh uring a 4 64"

Each argument is one configuration: <hot|mesh|local> <backend> <a|c|w|b|k> <cores> <in flight>. The number of cores also
limits the baseline: both processes are bound to CPUs 0..cores-1. --dir chooses the file system under test.
"""
import argparse, json, os, shutil, statistics, subprocess, tempfile, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KEYS = ["ops_s", "p50_us", "p99_us", "p999_us", "machine_cpu_us_op"]


def run(binary, base, cfg, seconds, depth):
    engine, backend, what, cores, open_ = cfg.split()
    d = tempfile.mkdtemp(prefix="ocdb-bench-", dir=base)
    try:
        cmd = ["taskset", "-c", f"0-{int(cores) - 1}", binary, "ycsb", engine, backend, d, what, cores, open_, str(seconds)]
        p = subprocess.run(cmd + ([str(depth)] if depth else []), capture_output=True, text=True, timeout=180)
        if p.returncode:
            raise SystemExit(f"{cfg}: {p.stderr[:2000]}")
        return json.loads(p.stdout) | {"run": cfg, "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    finally:
        shutil.rmtree(d)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("configs", nargs="+")
    a.add_argument("--out", required=True)
    a.add_argument("--rounds", type=int, default=5)
    a.add_argument("--seconds", type=float, default=5)
    a.add_argument("--depth", type=int)
    a.add_argument("--dir", default=tempfile.gettempdir())
    a.add_argument("--binary", default=str(ROOT / "cortex-rs/target/release/examples/ocdb-x100-bench"))
    a = a.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    seen = {c: [] for c in a.configs}
    with open(a.out, "a") as out:
        for r in range(a.rounds):
            # Every round starts with another configuration, so drift of the shared machine hits all of them.
            k = r % len(a.configs)
            for c in a.configs[k:] + a.configs[:k]:
                x = run(a.binary, a.dir, c, a.seconds, a.depth) | {"round": r}
                seen[c].append(x)
                print(json.dumps(x), file=out, flush=True)
    print(f"{'config':<24}{'ops/s median':>13}{'min':>12}{'max':>12}" + "".join(f"{k:>18}" for k in KEYS[1:]))
    for c, xs in seen.items():
        ops = [x["ops_s"] for x in xs]
        mid = [statistics.median(x[k] for x in xs) for k in KEYS]
        print(f"{c:<24}{mid[0]:>13,.0f}{min(ops):>12,.0f}{max(ops):>12,.0f}" + "".join(f"{v:>18,.2f}" for v in mid[1:]))


main()
