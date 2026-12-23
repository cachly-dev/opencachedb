#!/usr/bin/env bash
# Compiles the watch module against small stand-ins for ESP-IDF and runs it with threads on this machine.
set -euo pipefail
cd "$(dirname "$0")/.."
cargo build --locked --release -p opencachedb-nano-ffi
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
flags=(-O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined -Iarduino/test/stubs -Iarduino/OpenCacheDBNano/src)
gcc -std=gnu17 "${flags[@]}" -c arduino/OpenCacheDBNano/src/ocdb_bench.c -o "$out/bench.o"
g++ -std=gnu++17 "${flags[@]}" arduino/test/module.cpp "$out/bench.o" target/release/libocdb_nano.a -lpthread -o "$out/module"
"$out/module"
