/* C ABI of opencachedb-nano. The library is built by scripts/build-esp32c6.sh. */
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Error codes of opencachedb_nano_bench_run. */
#define OCDB_NANO_EARG (-1)         /* null, misaligned or too small */
#define OCDB_NANO_EINVALID (-2)     /* refused input */
#define OCDB_NANO_EINDEXFULL (-3)   /* no room in RAM */
#define OCDB_NANO_ELOGFULL (-4)     /* flash too small */
#define OCDB_NANO_ELOG (-5)         /* flash error */
#define OCDB_NANO_EUNFORMATTED (-6) /* flash holds something else */
#define OCDB_NANO_ECORRUPT (-7)     /* damage, or a row read back wrong */

/* Raw NOR flash for the write-ahead log. The functions return 0 on success. */
typedef struct {
    void *ctx;
    uint32_t size;
    int32_t (*read)(void *ctx, uint32_t at, uint8_t *buf, uint32_t len);
    int32_t (*write)(void *ctx, uint32_t at, const uint8_t *data, uint32_t len);
    int32_t (*erase)(void *ctx, uint32_t at, uint32_t len); /* multiples of 4096 */
} ocdb_nano_flash_t;

typedef struct {
    uint32_t reads_per_s;
    uint32_t writes_per_s;     /* commits of one row each */
    uint32_t rerank_us;        /* 20 candidates, mean */
    uint32_t online_update_us; /* one feedback, 19 pairs, mean */
    uint32_t sram_bytes;       /* the workspace; the task stack comes on top */
    uint32_t rows;
    uint8_t crc32c_ok;  /* check value matches, torn and damaged log handled */
    uint8_t learned_ok; /* 8 feedbacks moved the right document to the top */
    uint8_t durable;    /* 1: writes went to flash. 0: framed in RAM only */
    uint8_t reserved;
} ocdb_nano_report_t;

/* Bytes of workspace the benchmark needs, aligned to 4. */
size_t opencachedb_nano_workspace_size(void);

/* Runs the benchmark once and returns 0 or a code from above. Takes under a second plus the time to erase the flash;
 * give the task 12 KB of stack. now_us returns microseconds. flash may be NULL; otherwise its contents are ERASED. */
int32_t opencachedb_nano_bench_run(void *workspace, size_t len, uint64_t (*now_us)(void),
                                   const ocdb_nano_flash_t *flash, ocdb_nano_report_t *out);

#ifdef __cplusplus
}
#endif
