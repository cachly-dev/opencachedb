// Runs the watch module on this machine, see scripts/test-watch-module.sh.
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "OcdbBenchScreen.h"
#include "esp_stub.h"

#define CHECK(x) ((x) ? void() : (std::printf("%s:%d: %s\n", __FILE__, __LINE__, #x), std::exit(1)))

static std::mutex lock;
static std::atomic<int> tasks{0}, most_tasks{0}, blocks{0}, erased{0};
static std::atomic<size_t> free_bytes{300 * 1024};
static std::atomic<bool> tasks_allowed{true};
static std::vector<uint8_t> bytes(256 * 1024, 0);
static const esp_partition_t partition = {256 * 1024};

extern "C" {
void stub_lock() { lock.lock(); }
void stub_unlock() { lock.unlock(); }
const esp_partition_t *esp_partition_find_first(int type, int, const char *label) {
    return type == 0x40 && !std::strcmp(label, "ocdb") ? &partition : nullptr;
}
esp_err_t esp_partition_read(const esp_partition_t *, size_t at, void *b, size_t n) {
    return std::memcpy(b, &bytes.at(at), n), bytes.at(at + n - 1), ESP_OK;
}
esp_err_t esp_partition_write(const esp_partition_t *, size_t at, const void *d, size_t n) {
    for (size_t i = 0; i < n; i++) {
        CHECK(bytes.at(at + i) == 0xff);
        bytes[at + i] = static_cast<const uint8_t *>(d)[i];
    }
    return ESP_OK;
}
esp_err_t esp_partition_erase_range(const esp_partition_t *, size_t at, size_t n) {
    CHECK(at % 4096 == 0 && n == 4096 && at + n <= bytes.size());
    std::memset(&bytes[at], 0xff, n);
    erased++;
    return ESP_OK;
}
int64_t esp_timer_get_time() {
    using namespace std::chrono;
    return duration_cast<microseconds>(steady_clock::now().time_since_epoch()).count();
}
size_t heap_caps_get_free_size(uint32_t) { return free_bytes; }
void *heap_caps_malloc(size_t n, uint32_t) { return blocks++, std::malloc(n); }
void heap_caps_free(void *p) { blocks--, std::free(p); }
// 20 times faster than on the watch.
void vTaskDelay(uint32_t ms) { std::this_thread::sleep_for(std::chrono::microseconds(50 * ms)); }
void vTaskDelete(void *) { tasks--; }
int xTaskCreate(void (*f)(void *), const char *, uint32_t stack, void *arg, unsigned, void *) {
    CHECK(stack == 12288);
    if (!tasks_allowed) return 0;
    if (++tasks > most_tasks) most_tasks = tasks.load();
    std::thread(f, arg).detach();
    return pdPASS;
}
}

struct FakeDisplay {
    int w, h, x = 0, y = 0, size = 1, clears = 0;
    std::vector<std::string> lines = {};
    int width() { return w; }
    int height() { return h; }
    void fillScreen(uint16_t) { clears++, lines.clear(); }
    void setTextSize(int s) { size = s; }
    void setTextWrap(bool) {}
    void setTextColor(uint16_t, uint16_t) {}
    void setCursor(int cx, int cy) { x = cx, y = cy; }
    void print(const char *s) {
        CHECK(std::strlen(s) == OCDB_BENCH_COLUMNS);
        CHECK(x >= 0 && y >= 0 && x + 6 * size * OCDB_BENCH_COLUMNS <= w && y + 8 * size <= h);
        lines.push_back(s);
    }
};

template <class F>
static void wait_for(const char *what, F f) {
    for (int i = 0; i < 20000; i++, std::this_thread::sleep_for(std::chrono::milliseconds(1)))
        if (f()) return;
    std::printf("timeout: %s\n", what);
    std::exit(1);
}
static void wait_gone() {
    wait_for("task ends", [] { return tasks == 0; });
    CHECK(blocks == 0);
}
static ocdb_bench_state_t state() { return ocdb_bench_status().state; }

int main() {
    CHECK(state() == OCDB_BENCH_IDLE);
    FakeDisplay d{410, 502};
    OcdbBenchScreen screen;
    CHECK(screen.open(d));
    screen.draw(d);
    wait_for("repeats", [] { return ocdb_bench_status().runs >= 2; });
    d.lines.clear();
    screen.draw(d);
    for (auto &l : d.lines) std::printf("|%s|\n", l.c_str());
    CHECK(d.lines.size() == OCDB_BENCH_LINES && d.clears == 1);
    CHECK(d.lines[7].rfind("CRC OK  Ben OK", 0) == 0 && d.lines[2].find("RAM") != std::string::npos);
    CHECK(erased == 0);
    screen.close();
    wait_gone();
    FakeDisplay small{172, 320};
    OcdbBenchScreen other;
    other.draw(small);

    // Closing and opening quickly never leaves two tasks, two blocks or none.
    for (int i = 0; i < 200; i++) {
        CHECK(ocdb_bench_start(nullptr));
        std::this_thread::sleep_for(std::chrono::microseconds(i * 7 % 900));
        ocdb_bench_stop();
    }
    uint32_t runs = ocdb_bench_status().runs;
    CHECK(ocdb_bench_start(nullptr));
    wait_for("runs after restart", [&] { return ocdb_bench_status().runs > runs + 1; });
    CHECK(most_tasks == 1 && blocks == 1);
    ocdb_bench_stop();
    wait_gone();

    // Flash: exactly one run per start.
    runs = ocdb_bench_status().runs;
    CHECK(ocdb_bench_start("ocdb"));
    wait_gone();
    ocdb_bench_status_t s = ocdb_bench_status();
    CHECK(s.state == OCDB_BENCH_READY && s.runs == runs + 1 && s.report.durable && erased >= 64);
    CHECK(ocdb_bench_start("nvs"));
    wait_gone();
    CHECK(state() == OCDB_BENCH_NO_FLASH);

    // Too little memory: nothing is taken from the watchface.
    free_bytes = 170 * 1024;
    CHECK(ocdb_bench_start(nullptr));
    wait_gone();
    CHECK(state() == OCDB_BENCH_NO_MEMORY);
    tasks_allowed = false;
    CHECK(!ocdb_bench_start(nullptr));
    CHECK(state() == OCDB_BENCH_NO_MEMORY);
    std::puts("watch module: ok");
}
