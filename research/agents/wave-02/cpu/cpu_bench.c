#define _GNU_SOURCE
#include "bench.h"

#include <inttypes.h>
#include <math.h>
#include <omp.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/resource.h>
#include <time.h>

#define MIB (1024u * 1024u)
enum { STREAM_BYTES = 192 * MIB, ROWS = 2048, BLOCKS = 16, SAMPLES = 3, MAX_SWEEPS = 128 };
static const int cpus[] = {0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15};

struct job {
    const char *name;
    const void *input;
    const block_q8_K *q8;
    dot_fn fn;
    size_t block_bytes;
    double expected_dot;
    uint64_t expected_read;
};

static double now(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC_RAW, &t) != 0) {
        perror("clock_gettime");
        exit(1);
    }
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

static void *ram(size_t size) {
    void *p;
    if (posix_memalign(&p, 64, size)) {
        fprintf(stderr, "allocation failed: %zu bytes\n", size);
        exit(1);
    }
    return p;
}

static int measure(const struct job *j, int threads) {
    int sweeps = 0, go = 0, failure = 0;
    int on_cpu[16];
    double start = 0, elapsed = 0, dot_total[16];
    uint64_t stream_total[16];
    const size_t items = j->fn ? ROWS : STREAM_BYTES / sizeof(uint64_t);
    const double work = j->fn ? ROWS * BLOCKS * QK_K : STREAM_BYTES;
    const char *unit = j->fn ? "Gelem/s" : "GB/s";

    #pragma omp parallel num_threads(threads)
    {
        const int t = omp_get_thread_num(), n = omp_get_num_threads();
        const size_t lo = items * (size_t)t / (size_t)n;
        const size_t hi = items * (size_t)(t+1) / (size_t)n;
        on_cpu[t] = sched_getcpu();
        #pragma omp barrier
        #pragma omp masked
        {
            failure = n != threads;
            for (int i = 0; i < n; ++i) failure |= on_cpu[i] != cpus[i];
            if (failure) fprintf(stderr, "OpenMP team or affinity mismatch for %d/%d threads\n", n, threads);
            else if (!j->fn) {
                fprintf(stderr, "affinity %2d:", n);
                for (int i = 0; i < n; ++i) fprintf(stderr, " %d", on_cpu[i]);
                fputc('\n', stderr);
            }
        }
        #pragma omp barrier

        for (int sample = 0; sample <= SAMPLES && !failure; ++sample) {
            uint64_t r = 0;
            double d = 0;
            #pragma omp masked
            {
                sweeps = 0;
                start = now();
            }
            #pragma omp barrier
            do {
                if (!j->fn) r += read_sum((const uint64_t *)j->input + lo, hi - lo);
                else {
                    const uint8_t *p = j->input;
                    for (size_t i = lo; i < hi; ++i) d += j->fn(p + i*BLOCKS*j->block_bytes, j->q8, BLOCKS);
                }
                #pragma omp barrier
                #pragma omp masked
                {
                    ++sweeps;
                    elapsed = now() - start;
                    go = sample && elapsed < 0.022 && sweeps < MAX_SWEEPS;
                }
                #pragma omp barrier
            } while (go);
            stream_total[t] = r;
            dot_total[t] = d;
            #pragma omp barrier
            #pragma omp masked
            {
                uint64_t read_sum_all = 0;
                double dot_sum_all = 0;
                for (int i = 0; i < n; ++i) {
                    read_sum_all += stream_total[i];
                    dot_sum_all += dot_total[i];
                }
                if (j->fn) failure |= check_dot(j->name, dot_sum_all / sweeps, j->expected_dot, ROWS);
                else if (read_sum_all != j->expected_read * (uint64_t)sweeps) {
                    fprintf(stderr, "stream checksum failed at %d threads\n", n);
                    failure = 1;
                }
                if (sample && !failure) printf("%s,%d,%d,%d,%.9f,%.6f,%s\n", j->name, n, sample, sweeps,
                                            elapsed, work * sweeps / (elapsed * 1e9), unit);
            }
            #pragma omp barrier
        }
    }
    return failure;
}

static double cpu_seconds(struct timeval t) { return (double)t.tv_sec + (double)t.tv_usec*1e-6; }

int main(void) {
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("avx512vnni")) {
        fputs("AVX2 and AVX-512 VNNI required\n", stderr);
        return 1;
    }
    if (selfcheck()) return 1;
    omp_set_dynamic(0);
    uint64_t rng = UINT64_C(0x4297b41d8a68f05e);
    uint64_t *data = ram(STREAM_BYTES);
    block_iq1_s *a = ram(ROWS * BLOCKS * sizeof(*a));
    block_iq2_xxs *b = ram(ROWS * BLOCKS * sizeof(*b));
    block_q8_K *y = ram(BLOCKS * sizeof(*y));
    struct job jobs[] = {
        {"read_avx2", data, NULL, NULL, 0, 0, 0},
        {"iq1_avx2", a, y, iq1_avx2, sizeof(*a), 0, 0},
        {"iq1_vnni512", a, y, iq1_vnni512, sizeof(*a), 0, 0},
        {"iq2_avx2", b, y, iq2_avx2, sizeof(*b), 0, 0},
        {"iq2_vnni512", b, y, iq2_vnni512, sizeof(*b), 0, 0},
    };
    for (size_t i = 0; i < STREAM_BYTES / sizeof(*data); ++i) {
        data[i] = random_word(&rng);
        jobs[0].expected_read += data[i];
    }
    fill_iq(a, b, ROWS * BLOCKS, &rng);
    fill_q8(y, BLOCKS, &rng);
    for (size_t row = 0; row < ROWS; ++row) {
        const double ref[] = {reference_dot(1, a + row*BLOCKS, y, BLOCKS),
                              reference_dot(2, b + row*BLOCKS, y, BLOCKS)};
        for (size_t k = 1; k < sizeof(jobs)/sizeof(jobs[0]); ++k) {
            struct job *j = &jobs[k];
            const uint8_t *p = j->input;
            const float v = j->fn(p + row*BLOCKS*j->block_bytes, y, BLOCKS);
            if (check_dot(j->name, v, ref[(k-1)/2], row)) return 1;
            j->expected_dot += v;
        }
    }
    fprintf(stderr, "PASS: reference test on all %d timed rows per IQ format; stream checksum=%016" PRIx64 "\n",
            ROWS, jobs[0].expected_read);
    puts("kernel,threads,sample,sweeps,wall_s,rate,unit");
    const int counts[] = {1, 4, 8, 16};
    for (size_t t = 0; t < sizeof(counts)/sizeof(counts[0]); ++t) {
        for (size_t k = 0; k < sizeof(jobs)/sizeof(jobs[0]); ++k) {
            if (measure(&jobs[k], counts[t])) return 1;
        }
    }
    free(y);
    free(b);
    free(a);
    free(data);
    struct rusage u;
    if (getrusage(RUSAGE_SELF, &u) != 0) return 1;
    fprintf(stderr, "benchmark_cpu_user_s=%.6f benchmark_cpu_sys_s=%.6f peak_rss_KiB=%ld\n",
            cpu_seconds(u.ru_utime), cpu_seconds(u.ru_stime), u.ru_maxrss);
    return fflush(stdout) == EOF;
}
