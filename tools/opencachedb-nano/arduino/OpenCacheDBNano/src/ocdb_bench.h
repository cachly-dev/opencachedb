/* Runs the benchmark in a task of its own and hands out the results as numbers or as text.
 * Never touches the display: when and where to draw is up to the watchface. */
#pragma once

#include <stdbool.h>

#include "opencachedb_nano.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    OCDB_BENCH_IDLE = 0,
    OCDB_BENCH_RUNNING,   /* no result yet */
    OCDB_BENCH_READY,     /* report holds the latest result */
    OCDB_BENCH_NO_MEMORY, /* too little free RAM; the watchface keeps what it has */
    OCDB_BENCH_NO_FLASH,  /* partition not found or smaller than 256 KB */
    OCDB_BENCH_FAILED     /* error holds the OCDB_NANO_E* code */
} ocdb_bench_state_t;

typedef struct {
    ocdb_bench_state_t state;
    int32_t error;
    uint32_t runs;
    ocdb_nano_report_t report;
} ocdb_bench_status_t;

/* Starts measuring, call it when the screen opens. Returns at once.
 *
 * partition == NULL: repeats every 2 seconds until ocdb_bench_stop. No flash is touched; writes are not durable.
 * partition == label: runs ONCE, because every run ERASES the partition and flash wears out. Only partitions of the
 * custom type 0x40 are accepted, so that a wrong label cannot erase files, settings or firmware. The string must stay
 * valid until the run is over.
 *
 * Call it once per opening, not in every frame. Returns false if the task could not be created. */
bool ocdb_bench_start(const char *partition);

/* Call it when the screen closes. The task finishes its run and then frees all memory. */
void ocdb_bench_stop(void);

/* A consistent copy of the current state. Cheap, from any task. */
ocdb_bench_status_t ocdb_bench_status(void);

#define OCDB_BENCH_LINES 9
#define OCDB_BENCH_COLUMNS 20

/* Text of a line, padded with spaces to OCDB_BENCH_COLUMNS so that it overwrites the previous one. */
void ocdb_bench_line(const ocdb_bench_status_t *status, int line, char out[OCDB_BENCH_COLUMNS + 1]);

#ifdef __cplusplus
}
#endif
