// Draws the benchmark with any display class that has the Adafruit_GFX calls: Arduino_GFX, Adafruit_GFX, TFT_eSPI.
// With LVGL, put ocdb_bench_line() into labels instead.
#pragma once

#include "ocdb_bench.h"

class OcdbBenchScreen {
  public:
    // Clears the display and starts measuring. See ocdb_bench_start for `partition`.
    template <class Gfx>
    bool open(Gfx &gfx, const char *partition = nullptr) {
        gfx.fillScreen(BLACK_);
        first_ = true;
        return ocdb_bench_start(partition);
    }

    // Call it from the loop that draws. Only paints when something changed.
    template <class Gfx>
    void draw(Gfx &gfx) {
        const ocdb_bench_status_t s = ocdb_bench_status();
        if (!first_ && s.state == state_ && s.runs == runs_) return;
        first_ = false;
        state_ = s.state;
        runs_ = s.runs;
        // The built-in font has 6 x 8 pixels per character. One column stays free on each side.
        int size = gfx.width() / (6 * (OCDB_BENCH_COLUMNS + 2));
        if (size < 1) size = 1;
        const int step = 12 * size;
        const int x = (gfx.width() - 6 * size * OCDB_BENCH_COLUMNS) / 2;
        const int y = (gfx.height() - step * OCDB_BENCH_LINES) / 2;
        gfx.setTextSize(size);
        gfx.setTextWrap(false);
        for (int i = 0; i < OCDB_BENCH_LINES; i++) {
            char text[OCDB_BENCH_COLUMNS + 1];
            ocdb_bench_line(&s, i, text);
            gfx.setTextColor(color(s, i), BLACK_);
            gfx.setCursor(x < 0 ? 0 : x, y + i * step);
            gfx.print(text);
        }
    }

    // Stops measuring and frees the memory. The watchface has to redraw itself.
    void close() { ocdb_bench_stop(); }

  private:
    // RGB565
    static constexpr uint16_t BLACK_ = 0x0000, WHITE_ = 0xFFFF, CYAN_ = 0x07FF, GREEN_ = 0x07E0, RED_ = 0xF800;

    static uint16_t color(const ocdb_bench_status_t &s, int line) {
        if (line == 0) return CYAN_;
        if (line == 7) return s.report.crc32c_ok && s.report.learned_ok ? GREEN_ : RED_;
        if (line == 8 && s.state > OCDB_BENCH_READY) return RED_;
        return WHITE_;
    }

    bool first_ = true;
    ocdb_bench_state_t state_ = OCDB_BENCH_IDLE;
    uint32_t runs_ = 0;
};
