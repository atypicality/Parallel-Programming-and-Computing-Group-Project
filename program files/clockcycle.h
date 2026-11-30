#ifndef CLOCKCYCLE_H
#define CLOCKCYCLE_H

#include <stdint.h>

#define CLOCK_FREQ_HZ 512000000.0

#if defined(__powerpc64__) || defined(__ppc64__)
static inline uint64_t clock_now(void) {
    unsigned int tbl, tbu0, tbu1;
    do {
        __asm__ __volatile__("mftbu %0" : "=r"(tbu0));
        __asm__ __volatile__("mftb %0"  : "=r"(tbl));
        __asm__ __volatile__("mftbu %0" : "=r"(tbu1));
    } while (tbu0 != tbu1);
    return (((uint64_t)tbu0) << 32) | tbl;
}
#else
#include <time.h>
static inline uint64_t clock_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)(ts.tv_sec * 1000000000ULL + ts.tv_nsec);
}
#undef CLOCK_FREQ_HZ
#define CLOCK_FREQ_HZ 1000000000.0
#endif

static inline double ticks_to_sec(uint64_t ticks) {
    return (double)ticks / CLOCK_FREQ_HZ;
}

#endif // CLOCKCYCLE_H