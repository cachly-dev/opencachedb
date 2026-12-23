# openCacheDB Nano + Ben Nano

The hot index of openCacheDB v0.4 and the Ben reranker, rebuilt for the ESP32-C6 (RISC-V, 160 MHz, 512 KB SRAM, no
FPU). Rust without `std`, without a heap and without `unsafe`. Comes with a benchmark screen for a watch.

**Status:** tested on a desktop and, as the real RISC-V build, in QEMU. **Never run on a watch, and the sketch has not
been compiled with the Arduino or ESP-IDF toolchain yet.** So there are no speed or power figures for the ESP32-C6
here; the screen exists to measure them.

## Memory

All buffers have a fixed size. A change that breaks a limit does not compile (`src/lib.rs`).

| Part | Bytes | Limit |
|---|---:|---:|
| Index: 88 KB rows, 8 KB table, 1 KB frame buffer | 99,344 | |
| RAM log for benchmark and recovery check | 16,384 | with the index: 128 KB |
| Ben: word statistics, weights, covariance, 4,096 word pairs | 21,736 | 35 KB |
| One query with 20 candidates | 5,368 | with Ben: 48 KB |
| Stack of the task | 12,288 | |
| **Total** | **155,120** | **200 KB** |

The RISC-V build uses 7,296 bytes of that stack. The benchmark program with the library takes about 77 KB of flash.

The index holds 2,503 rows with an 8-byte key and a 24-byte value, at most 3,072 rows of any size. The benchmark uses
2,068. When it is full, new rows are refused; nothing is evicted.

## Flash it

### 1. Build the library (on your computer)

Needs [Rust](https://rustup.rs). From this folder:

```bash
scripts/build-esp32c6.sh
```

### 2. Install it as an Arduino library

```bash
cp -r arduino/OpenCacheDBNano ~/Arduino/libraries/       # macOS: ~/Documents/Arduino/libraries/
```

In the Arduino IDE install the board package **esp32 by Espressif** (3.x) and the library **GFX Library for Arduino**.

### 3. Set the pins

The example is set up for the **Waveshare ESP32-C6-Touch-AMOLED-2.06** (CO5300, 410 × 502), with the values from
Waveshare's own example. For another watch, change the two lines with `bus` and `gfx` in `BenchScreen.ino`; the
manufacturer's display example has them.

### 4. Flash

The example **replaces the firmware**, watchface included. Save the old one first (16 MB flash; the port differs):

```bash
esptool --chip esp32c6 -p /dev/ttyACM0 read-flash 0 0x1000000 watch-backup.bin
```

(esptool 5; older versions spell it `read_flash` and `write_flash`.)

Then open *File › Examples › OpenCacheDBNano › BenchScreen*, choose *ESP32C6 Dev Module* and upload. Settings for the
Waveshare board: *USB CDC On Boot: Enabled*, *Flash Size: 16MB*, *Partition Scheme: 16M Flash (3MB APP/9.9MB FATFS)*.
With `arduino-cli`:

```bash
FQBN=esp32:esp32:esp32c6:CDCOnBoot=cdc,FlashSize=16M,PartitionScheme=app3M_fat9M_16MB
arduino-cli compile --upload --fqbn $FQBN -p /dev/ttyACM0 arduino/OpenCacheDBNano/examples/BenchScreen
```

If the port does not appear, hold BOOT while plugging in the watch. The results also go to the serial monitor
(115200 baud), so a wrong display pin does not hide them. To get the old firmware back:

```bash
esptool --chip esp32c6 -p /dev/ttyACM0 write-flash 0 watch-backup.bin
```

## Into an existing watchface

The module runs in a task of its own with low priority. It draws only when you call `draw`, takes its memory when the
screen opens and gives it back after it closes.

```cpp
#include <OcdbBenchScreen.h>
OcdbBenchScreen bench;

bench.open(*gfx);    // once, when the user opens the screen
bench.draw(*gfx);    // in the drawing loop while it is open; paints only when there is something new
bench.close();       // when leaving; then redraw the watchface
```

`gfx` can be Arduino_GFX, Adafruit_GFX or TFT_eSPI. With LVGL, use `ocdb_bench_start`, `ocdb_bench_line` and
`ocdb_bench_stop` from `ocdb_bench.h` and put the lines into labels with a monospaced font.

It needs 143 KB in **one piece**. If less than that plus 32 KB is free, it shows "too little RAM" and leaves the
watchface alone. That is likely while Wi-Fi or large LVGL buffers are active.

**ESP-IDF:** build the library, then add `arduino/OpenCacheDBNano` to `EXTRA_COMPONENT_DIRS` and `OpenCacheDBNano` to
the `REQUIRES` of your component.

## What the screen shows

| Line | Meaning |
|---|---|
| `Reads` | Lookups of random keys per second, 2,068 rows loaded |
| `Writes` | Commits of one row each per second. `RAM`: the frame with CRC32C is built and copied, but **not durable** |
| `Rerank` | Mean time to order 20 candidates, reading them from the index included |
| `Learn` | Mean time to learn from one feedback with 19 pairs |
| `SRAM` | Workspace plus stack |
| `CRC` | CRC-32C check value matches, a torn log loses only the unconfirmed row, a damaged one is reported |
| `Ben` | Eight feedbacks moved the right document to the top |

The display and touch tasks share the only fast core, so times include their interruptions.

**Durable writes.** `bench.open(*gfx, "ocdb")` writes to flash instead. That needs a partition of the custom type 0x40:

```csv
ocdb, 0x40, 0x00, , 256K,
```

Each run **erases this partition**, so it runs once per opening instead of every 2 seconds: flash lasts for roughly
100,000 erases. Other partition types are refused.

## Differences to the big versions

| | openCacheDB v0.4 | Nano |
|---|---|---|
| Rows | 16 KiB chunks, 256 shards with locks | one slab, one writer |
| Marker per row | 4 bytes | 2 bytes |
| Tenant | text | number (`u16`) |
| Checksum | CRC-32 | CRC-32C |
| Log | files, rewritten to Parquet | two halves of flash, snapshot in turns |
| Hash | SipHash | FNV-1a with a seed; an attacker who measures lookups can force collisions |

| | `cortex-ltr` | Ben Nano |
|---|---|---|
| Features | 32, plus 15 with a neural encoder | 16 |
| Fixed weights | trained | **set by hand; ranking quality not measured** |
| Similarity | vectors of a 33M encoder | 1-bit sketch in the manner of RaBitQ over words and trigrams: finds related spellings, **not synonyms** |
| Numbers | `f64` | `f32`, sketches in integers |

Limits:

- Ben's learned state lives in RAM only and is gone after a reset.
- When half of the log is full, the next write pauses to erase the other half and write a snapshot. Give the log at
  least 256 KB.
- Damage to the very last frame looks like a torn write, because nothing follows it.
- Text beyond 64 words per document and 32 per query is ignored. Keys and values have at most 255 bytes.
- After 65 535 observed texts all word counters are halved, so that frequent words do not start to look rare.

## Tests

```bash
cargo test --workspace --release
cargo clippy --workspace --all-targets -- -D warnings
scripts/test-rv32.sh            # RISC-V build in QEMU, checks results and stack
scripts/test-watch-module.sh    # the watch module with threads instead of FreeRTOS, under ASan and UBSan
```

`a_power_cut_at_any_byte_loses_no_confirmed_commit` cuts the power after every single programmed byte and erased sector
of a run with several snapshots, reopens the log and compares all rows.

`unsafe` exists only in `ffi/` and `wasm/`: exporting a function already counts as `unsafe`, so the core cannot do it
itself. `wasm/` is the interface for the NPC demo on openben.dev (`tools/openben-npc-demo`).
