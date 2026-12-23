#!/usr/bin/env bash
# Runs the ESP32-C6 build of the library in QEMU: same instruction set and soft float, but no statement about speed.
# Needs: apt-get install qemu-user gcc-riscv64-unknown-elf
set -euo pipefail
cd "$(dirname "$0")/.."
lib=$(scripts/build-esp32c6.sh | tail -1)
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
riscv64-unknown-elf-gcc -march=rv32imac_zicsr_zifencei -mabi=ilp32 -O2 -Wall -Wextra -Werror -ffreestanding -nostdlib -static \
    -Iarduino/OpenCacheDBNano/src ffi/tests/rv32.c "$lib" -Wl,--gc-sections -o "$out/rv32"
riscv64-unknown-elf-size "$out/rv32"
qemu-riscv32 "$out/rv32"
