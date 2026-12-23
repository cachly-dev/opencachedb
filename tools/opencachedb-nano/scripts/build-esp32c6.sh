#!/usr/bin/env bash
# Builds the static library for the ESP32-C6 and puts it where the Arduino IDE and ESP-IDF look for it.
set -euo pipefail
cd "$(dirname "$0")/.."
target=riscv32imac-unknown-none-elf
rustup target add "$target"
cargo build --locked --release -p opencachedb-nano-ffi --target "$target"
out=arduino/OpenCacheDBNano/src/esp32c6
mkdir -p "$out"
cp "target/$target/release/libocdb_nano.a" "$out/"
echo "$out/libocdb_nano.a"
