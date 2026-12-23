#include "ocdb_bench.h"

#include <inttypes.h>
#include <stdio.h>
#include <string.h>

#include "esp_heap_caps.h"
#include "esp_partition.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

/* Same as TASK_STACK_BYTES in src/lib.rs. ESP-IDF counts stacks in bytes. */
#define STACK_BYTES 12288
/* Left for the watchface after the workspace is taken. */
#define RESERVE_BYTES (32 * 1024)
#define FLASH_BYTES (256 * 1024)
#define FLASH_TYPE 0x40
#define PAUSE_MS 2000

_Static_assert(sizeof(ocdb_nano_report_t) == 28, "layout differs from ffi/src/lib.rs");

static portMUX_TYPE s_lock = portMUX_INITIALIZER_UNLOCKED;
/* All guarded by s_lock. */
static ocdb_bench_status_t s_status;
static uint32_t s_request; /* counts the starts */
static bool s_wanted;      /* false after a stop */
static bool s_alive;
static const char *s_partition;

static uint64_t now_us(void) { return (uint64_t)esp_timer_get_time(); }

static int32_t flash_read(void *ctx, uint32_t at, uint8_t *buf, uint32_t len) {
    return esp_partition_read((const esp_partition_t *)ctx, at, buf, len);
}
static int32_t flash_write(void *ctx, uint32_t at, const uint8_t *data, uint32_t len) {
    return esp_partition_write((const esp_partition_t *)ctx, at, data, len);
}
static int32_t flash_erase(void *ctx, uint32_t at, uint32_t len) {
    /* Sector by sector, so that the display task gets its turn. */
    for (uint32_t end = at + len; at < end; at += 4096) {
        esp_err_t e = esp_partition_erase_range((const esp_partition_t *)ctx, at, 4096);
        if (e != ESP_OK) return e;
        vTaskDelay(1);
    }
    return 0;
}

/* Whether this request still counts: neither stopped nor replaced by another start. */
static bool wanted(uint32_t request) {
    portENTER_CRITICAL(&s_lock);
    bool w = s_wanted && s_request == request;
    portEXIT_CRITICAL(&s_lock);
    return w;
}

static void publish(ocdb_bench_state_t state, int32_t error, const ocdb_nano_report_t *report) {
    portENTER_CRITICAL(&s_lock);
    s_status.state = state;
    s_status.error = error;
    if (report) {
        s_status.report = *report;
        s_status.runs++;
    }
    portEXIT_CRITICAL(&s_lock);
}

/* One run. Returns false if repeating makes no sense. */
static bool run(void *workspace, size_t size, const char *partition) {
    ocdb_nano_flash_t flash = {NULL, 0, flash_read, flash_write, flash_erase};
    if (partition) {
        const esp_partition_t *p =
            esp_partition_find_first((esp_partition_type_t)FLASH_TYPE, ESP_PARTITION_SUBTYPE_ANY, partition);
        if (!p || p->size < FLASH_BYTES) {
            publish(OCDB_BENCH_NO_FLASH, 0, NULL);
            return false;
        }
        flash.ctx = (void *)p;
        flash.size = FLASH_BYTES;
    }
    ocdb_nano_report_t report;
    int32_t e = opencachedb_nano_bench_run(workspace, size, now_us, partition ? &flash : NULL, &report);
    if (e != 0) {
        publish(OCDB_BENCH_FAILED, e, NULL);
        return false;
    }
    publish(OCDB_BENCH_READY, 0, &report);
    return partition == NULL;
}

static void measure(uint32_t request, const char *partition) {
    const uint32_t caps = MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT;
    size_t size = opencachedb_nano_workspace_size();
    void *workspace = NULL;
    if (heap_caps_get_free_size(caps) >= size + RESERVE_BYTES) workspace = heap_caps_malloc(size, caps);
    if (!workspace) {
        publish(OCDB_BENCH_NO_MEMORY, 0, NULL);
        return;
    }
    while (wanted(request) && run(workspace, size, partition)) {
        for (int ms = 0; ms < PAUSE_MS && wanted(request); ms += 100) vTaskDelay(pdMS_TO_TICKS(100));
    }
    heap_caps_free(workspace);
}

static void task(void *arg) {
    (void)arg;
    uint32_t handled = 0;
    for (;;) {
        /* Deciding to end and saying so is one step: a start sees either a task that will notice it, or none. */
        portENTER_CRITICAL(&s_lock);
        bool go = s_wanted && s_request != handled;
        const char *partition = s_partition;
        handled = s_request;
        if (!go) s_alive = false;
        portEXIT_CRITICAL(&s_lock);
        if (!go) break;
        measure(handled, partition);
    }
    vTaskDelete(NULL);
}

bool ocdb_bench_start(const char *partition) {
    portENTER_CRITICAL(&s_lock);
    bool create = !s_alive;
    /* Already measuring the same thing: keep going. */
    if (create || !s_wanted || s_partition != partition) {
        s_request = s_request == UINT32_MAX ? 1 : s_request + 1;
        s_status.state = OCDB_BENCH_RUNNING;
    }
    s_alive = true;
    s_wanted = true;
    s_partition = partition;
    portEXIT_CRITICAL(&s_lock);
    if (!create) return true;
    /* Lowest priority above idle: display and touch go first. */
    if (xTaskCreate(task, "ocdb_bench", STACK_BYTES, NULL, tskIDLE_PRIORITY + 1, NULL) == pdPASS) return true;
    portENTER_CRITICAL(&s_lock);
    s_alive = false;
    s_wanted = false;
    s_status.state = OCDB_BENCH_NO_MEMORY;
    portEXIT_CRITICAL(&s_lock);
    return false;
}

void ocdb_bench_stop(void) {
    portENTER_CRITICAL(&s_lock);
    s_wanted = false;
    portEXIT_CRITICAL(&s_lock);
}

ocdb_bench_status_t ocdb_bench_status(void) {
    portENTER_CRITICAL(&s_lock);
    ocdb_bench_status_t copy = s_status;
    portEXIT_CRITICAL(&s_lock);
    return copy;
}

static const char *state_text(ocdb_bench_state_t state) {
    switch (state) {
        case OCDB_BENCH_IDLE: return "off";
        case OCDB_BENCH_RUNNING: return "measuring ...";
        case OCDB_BENCH_READY: return "ok";
        case OCDB_BENCH_NO_MEMORY: return "too little RAM";
        case OCDB_BENCH_NO_FLASH: return "no partition";
        case OCDB_BENCH_FAILED: return "failed";
    }
    return "?";
}

void ocdb_bench_line(const ocdb_bench_status_t *status, int line, char out[OCDB_BENCH_COLUMNS + 1]) {
    const ocdb_nano_report_t *r = &status->report;
    char text[48] = "";
    bool has = status->runs > 0;
    switch (line) {
        case 0: snprintf(text, sizeof text, "openCacheDB + Ben"); break;
        case 1: if (has) snprintf(text, sizeof text, "Reads  %" PRIu32 "/s", r->reads_per_s); break;
        case 2: if (has) snprintf(text, sizeof text, "Writes %" PRIu32 "/s %s", r->writes_per_s, r->durable ? "" : "RAM"); break;
        case 3: if (has) snprintf(text, sizeof text, "Rerank %" PRIu32 " us", r->rerank_us); break;
        case 4: if (has) snprintf(text, sizeof text, "Learn  %" PRIu32 " us", r->online_update_us); break;
        case 5: if (has) snprintf(text, sizeof text, "SRAM   %" PRIu32 " KB", (r->sram_bytes + STACK_BYTES + 1023) / 1024); break;
        case 6: if (has) snprintf(text, sizeof text, "Rows   %" PRIu32, r->rows); break;
        case 7:
            if (has) snprintf(text, sizeof text, "CRC %s  Ben %s", r->crc32c_ok ? "OK" : "BAD", r->learned_ok ? "OK" : "BAD");
            break;
        case 8:
            if (status->state == OCDB_BENCH_FAILED) {
                snprintf(text, sizeof text, "failed: %" PRId32, status->error);
            } else {
                snprintf(text, sizeof text, "#%" PRIu32 " %s", status->runs, state_text(status->state));
            }
            break;
        default: break;
    }
    snprintf(out, OCDB_BENCH_COLUMNS + 1, "%-*.*s", OCDB_BENCH_COLUMNS, OCDB_BENCH_COLUMNS, text);
}
