/* Freestanding Linux program for qemu-riscv32, see scripts/test-rv32.sh. */
#include "opencachedb_nano.h"

#define FLASH (256 * 1024)
#define STACK 12288

static uint32_t workspace[200 * 1024 / 4];
static uint8_t flash_bytes[FLASH];
static uint8_t stack[STACK] __attribute__((aligned(16)));

static long sys(long n, long a, long b, long c) {
    register long a7 __asm__("a7") = n, a0 __asm__("a0") = a, a1 __asm__("a1") = b, a2 __asm__("a2") = c;
    __asm__ volatile("ecall" : "+r"(a0) : "r"(a1), "r"(a2), "r"(a7) : "memory");
    return a0;
}
static void quit(int code) {
    for (;;) sys(93, code, 0, 0);
}
void abort(void) { quit(134); }

static void text(const char *s) {
    long n = 0;
    while (s[n]) n++;
    sys(64, 1, (long)s, n);
}
static void number(const char *name, uint32_t n) {
    char b[12], *p = b + 11;
    *p = 0;
    do *--p = '0' + n % 10; while (n /= 10);
    text(name), text(" "), text(p), text("\n");
}
static void check(int ok, const char *what) {
    if (!ok) text("FAILED: "), text(what), text("\n"), quit(1);
}

static uint64_t now_us(void) {
    int64_t t[2];
    sys(403, 1, (long)t, 0); /* clock_gettime64, monotonic */
    return (uint64_t)t[0] * 1000000 + (uint32_t)t[1] / 1000;
}

static int32_t fread_(void *c, uint32_t at, uint8_t *b, uint32_t n) {
    (void)c;
    if (at > FLASH || n > FLASH - at) return 1;
    while (n--) *b++ = flash_bytes[at++];
    return 0;
}
static int32_t fwrite_(void *c, uint32_t at, const uint8_t *b, uint32_t n) {
    (void)c;
    if (at > FLASH || n > FLASH - at) return 1;
    for (; n--; at++, b++) {
        if (flash_bytes[at] != 0xff) return 2; /* not erased */
        flash_bytes[at] = *b;
    }
    return 0;
}
static int32_t ferase_(void *c, uint32_t at, uint32_t n) {
    (void)c;
    if (at % 4096 || n % 4096 || at > FLASH || n > FLASH - at) return 1;
    while (n--) flash_bytes[at++] = 0xff;
    return 0;
}

static ocdb_nano_report_t report;
static const ocdb_nano_flash_t *flash;
static int32_t result;

static void bench(void) {
    result = opencachedb_nano_bench_run(workspace, sizeof workspace, now_us, flash, &report);
}

/* Runs bench() on a stack of the size it gets on the watch and returns how much of it was used. */
static uint32_t on_small_stack(void) {
    for (uint32_t i = 0; i < STACK; i++) stack[i] = 0xa5;
    register uint8_t *top __asm__("s1") = stack + STACK;
    __asm__ volatile("mv s2, sp\n mv sp, %0\n jalr %1\n mv sp, s2"
                     :
                     : "r"(top), "r"(bench)
                     : "ra", "s2", "t0", "t1", "t2", "t3", "t4", "t5", "t6", "a0", "a1", "a2", "a3", "a4", "a5", "a6",
                       "a7", "memory");
    uint32_t free = 0;
    while (free < STACK && stack[free] == 0xa5) free++;
    return STACK - free;
}

void _start(void) {
    __asm__ volatile(".option push\n.option norelax\nla gp, __global_pointer$\n.option pop");
    check(opencachedb_nano_bench_run(0, sizeof workspace, now_us, 0, &report) == OCDB_NANO_EARG, "null accepted");
    check(opencachedb_nano_bench_run(workspace, 1000, now_us, 0, &report) == OCDB_NANO_EARG, "small accepted");
    const ocdb_nano_flash_t f = {0, FLASH, fread_, fwrite_, ferase_};
    for (int i = 0; i < 2; i++) {
        flash = i ? &f : 0;
        uint32_t used = on_small_stack();
        number(i ? "flash: result" : "ram: result", (uint32_t)-result);
        check(result == 0, "bench_run");
        check(report.crc32c_ok && report.learned_ok && report.durable == i, "self checks");
        check(report.rows > 2000 && report.reads_per_s && report.writes_per_s, "rates");
        check(report.rerank_us && report.online_update_us, "times");
        number("  stack bytes", used);
        check(used <= 8192, "less than 4 KB of the stack left");
    }
    number("sram bytes", report.sram_bytes);
    check(report.sram_bytes == opencachedb_nano_workspace_size() && report.sram_bytes + STACK < 200000, "budget");
    quit(0);
}
