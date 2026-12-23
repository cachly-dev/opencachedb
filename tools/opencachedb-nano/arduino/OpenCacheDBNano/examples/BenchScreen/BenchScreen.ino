// Benchmark screen on its own. Replaces the firmware of the watch: to keep a watchface, see "Into an existing
// watchface" in the README.
//
// Pins and driver: Waveshare ESP32-C6-Touch-AMOLED-2.06 (CO5300, 410 x 502), taken from pin_config.h and
// 01_HelloWorld in github.com/waveshareteam/ESP32-C6-Touch-AMOLED-2.06. ANOTHER WATCH NEEDS OTHER VALUES HERE.
#include <Arduino_GFX_Library.h>
#include <OcdbBenchScreen.h>

Arduino_DataBus *bus = new Arduino_ESP32QSPI(5 /* CS */, 0 /* SCK */, 1, 2, 3, 4 /* SDIO0-3 */);
Arduino_GFX *gfx = new Arduino_CO5300(bus, 11 /* RST */, 0 /* rotation */, 410, 502, 22, 0, 0, 0 /* offsets */);

OcdbBenchScreen screen;
uint32_t printed = 0;

void setup() {
    Serial.begin(115200);
    if (!gfx->begin()) Serial.println("display not found, results only here");
    screen.open(*gfx);
}

void loop() {
    screen.draw(*gfx);
    const ocdb_bench_status_t s = ocdb_bench_status();
    if (s.runs != printed || s.state > OCDB_BENCH_READY) {
        printed = s.runs;
        for (int i = 0; i < OCDB_BENCH_LINES; i++) {
            char line[OCDB_BENCH_COLUMNS + 1];
            ocdb_bench_line(&s, i, line);
            Serial.println(line);
        }
    }
    delay(s.state > OCDB_BENCH_READY ? 2000 : 100);
}
