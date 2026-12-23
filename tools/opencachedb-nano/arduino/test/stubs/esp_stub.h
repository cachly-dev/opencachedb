// Stand-ins for the few ESP-IDF calls of ocdb_bench.c. FreeRTOS tasks are threads.
#pragma once
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef int esp_err_t;
#define ESP_OK 0
typedef struct {
    uint32_t size;
} esp_partition_t;
typedef int esp_partition_type_t;
#define ESP_PARTITION_SUBTYPE_ANY 0xff
const esp_partition_t *esp_partition_find_first(esp_partition_type_t type, int subtype, const char *label);
esp_err_t esp_partition_read(const esp_partition_t *p, size_t at, void *buf, size_t len);
esp_err_t esp_partition_write(const esp_partition_t *p, size_t at, const void *data, size_t len);
esp_err_t esp_partition_erase_range(const esp_partition_t *p, size_t at, size_t len);
int64_t esp_timer_get_time(void);
#define MALLOC_CAP_INTERNAL 1
#define MALLOC_CAP_8BIT 2
size_t heap_caps_get_free_size(uint32_t caps);
void *heap_caps_malloc(size_t size, uint32_t caps);
void heap_caps_free(void *p);
typedef int portMUX_TYPE;
#define portMUX_INITIALIZER_UNLOCKED 0
void stub_lock(void);
void stub_unlock(void);
#define portENTER_CRITICAL(m) ((void)(m), stub_lock())
#define portEXIT_CRITICAL(m) ((void)(m), stub_unlock())
#define pdPASS 1
#define pdMS_TO_TICKS(ms) (ms)
#define tskIDLE_PRIORITY 0
void vTaskDelay(uint32_t ticks);
void vTaskDelete(void *task);
int xTaskCreate(void (*f)(void *), const char *name, uint32_t stack, void *arg, unsigned priority, void *handle);
#ifdef __cplusplus
}
#endif
