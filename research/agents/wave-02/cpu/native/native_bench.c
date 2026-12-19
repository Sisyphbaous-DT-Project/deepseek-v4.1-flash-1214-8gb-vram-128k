#define _GNU_SOURCE
#include "../bench.h"
#include "ggml-cpu/quants.h"

#include <float.h>
#include <inttypes.h>
#include <math.h>
#include <omp.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>

_Static_assert(sizeof(block_q5_K) == 176 && sizeof(block_q6_K) == 210 && sizeof(block_q8_0) == 34,
               "unexpected dense block layout");

enum { ROWS = 65536, COLS = 4096, BATCH = 4, SAMPLES = 3, PROBES = 257 };
enum format { IQ1, IQ2, Q5, Q6, Q8 };
static const int cpu_ids[] = {0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15};
static const int counts[] = {1, 4, 8, 16};
static const uint16_t scales[] = {0x2400, 0x2600, 0x2800, 0x2a00};

typedef void (*ggml_dot)(int, float *, size_t, const void *, size_t, const void *, size_t, int);
struct format_spec { const char *name; ggml_dot dot; size_t block_bytes; size_t block_elems; };
static const struct format_spec spec[] = {
    [IQ1] = {"IQ1_S", ggml_vec_dot_iq1_s_q8_K, sizeof(block_iq1_s), QK_K},
    [IQ2] = {"IQ2_XXS", ggml_vec_dot_iq2_xxs_q8_K, sizeof(block_iq2_xxs), QK_K},
    [Q5] = {"Q5_K", ggml_vec_dot_q5_K_q8_K, sizeof(block_q5_K), QK_K},
    [Q6] = {"Q6_K", ggml_vec_dot_q6_K_q8_K, sizeof(block_q6_K), QK_K},
    [Q8] = {"Q8_0", ggml_vec_dot_q8_0_q8_0, sizeof(block_q8_0), QK8_0},
};

struct job {
    const struct format_spec *format;
    const uint8_t *w;
    size_t w_stride;
    const void *y[BATCH];
};

void init_fp16(void);

static void *ram(size_t bytes) {
    void *p = NULL;
    if (posix_memalign(&p, 64, bytes)) {
        fprintf(stderr, "allocation failed for %zu bytes\n", bytes);
        exit(1);
    }
    return p;
}

static double seconds(const struct timeval t) { return (double)t.tv_sec + 1e-6*(double)t.tv_usec; }

static double now(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC_RAW, &t)) {
        perror("clock_gettime");
        exit(1);
    }
    return (double)t.tv_sec + 1e-9*(double)t.tv_nsec;
}

static void weight_matrix(enum format k, uint8_t *w, size_t blocks, uint64_t seed) {
    const size_t bytes = spec[k].block_bytes;
    for (size_t i = 0; i < blocks; ++i) {
        uint8_t *p = w + i*bytes;
        for (size_t off = 0; off < bytes; off += 8) {
            const uint64_t v = random_word(&seed);
            memcpy(p+off, &v, bytes-off < 8 ? bytes-off : 8);
        }
        const uint16_t d = scales[random_word(&seed) & 3];
        const size_t d_off = k == Q6 ? offsetof(block_q6_K, d) : 0;
        memcpy(p + d_off, &d, sizeof(d));
        if (k == Q5) {
            const uint16_t dmin = scales[random_word(&seed) & 3];
            memcpy(p+2, &dmin, sizeof(dmin));
        }
        if (k == Q8) for (size_t j = 2; j < bytes; ++j) if (p[j] == 128) p[j] = 129;
    }
}

static void activation_q8_0(block_q8_0 y[COLS/QK8_0], uint64_t *rng) {
    for (size_t i = 0; i < COLS/QK8_0; ++i) {
        y[i].d = scales[random_word(rng) & 3];
        for (size_t j = 0; j < QK8_0; ++j) y[i].qs[j] = (int8_t)((int)(random_word(rng) % 255) - 127);
    }
}

static double half_ref(unsigned u) {
    const unsigned e = (u >> 10) & 31u, m = u & 1023u;
    const double z = e ? ldexp(m + 1024u, (int)e - 25) : ldexp(m, -24);
    return u & 32768u ? -z : z;
}

static double dense_dot(enum format k, const void *w, const void *y, size_t n, double *mass) {
    double result = 0, magnitude = 0;
    if (k == Q8) {
        const block_q8_0 *a = w, *b = y;
        for (size_t i = 0; i < n/QK8_0; ++i) {
            const double dx = half_ref(a[i].d), dy = half_ref(b[i].d);
            for (size_t j = 0; j < QK8_0; ++j) result += (dx * a[i].qs[j]) * (dy * b[i].qs[j]);
        }
        *mass = 0;
        return result;
    }
    const block_q8_K *v = y;
    const block_q5_K *a = w;
    const block_q6_K *b = w;
    for (size_t i = 0; i < n/QK_K; ++i) {
        const double dx = half_ref(k == Q5 ? a[i].d : b[i].d);
        const double dm = k == Q5 ? half_ref(a[i].dmin) : 0;
        for (unsigned j = 0; j < QK_K; ++j) {
            double x;
            if (k == Q5) {
                const unsigned g = j / 32, l = j % 32, ix = j / 64 * 32 + l;
                const uint8_t *scales5 = a[i].scales;
                const unsigned sc = g < 4 ? scales5[g] % 64 : scales5[g+4] % 16 + 16*(scales5[g-4]/64);
                const unsigned mn = g < 4 ? scales5[g+4] % 64 : scales5[g+4] / 16 + 16*(scales5[g]/64);
                const unsigned q = ((a[i].qs[ix] >> (4*(g%2))) & 15u) + 16u*((a[i].qh[l] >> g) & 1u);
                x = dx*sc*q - dm*mn;
            } else {
                const unsigned h = j/128, g = (j/32)%4, l = j%32;
                const unsigned lo = (b[i].ql[64*h + 32*(g%2) + l] >> (4*(g/2))) & 15u;
                const unsigned hi = (b[i].qh[32*h + l] >> (2*g)) & 3u;
                x = dx * b[i].scales[j/16] * ((int)(lo + 16*hi) - 32);
            }
            const double product = x*((double)v[i].d * v[i].qs[j]);
            result += product;
            magnitude += fabs(product);
        }
    }
    *mass = magnitude;
    return result;
}

static int q6_check_split(const struct job *j, const block_q6_K *w, const block_q8_K *y, double *split) {
    *split = 0;
    for (size_t i = 0; i < COLS/QK_K; ++i) {
        float got = NAN;
        double mass;
        const double want = dense_dot(Q6, w+i, y+i, QK_K, &mass);
        j->format->dot(QK_K, &got, 0, w+i, 0, y+i, 0, 1);
        if (!isfinite(got) || fabs(got - want) > 1e-5 + 8*FLT_EPSILON*mass) return 1;
        *split += got;
    }
    return 0;
}

static int probes(enum format k, const struct job *j) {
    double max_error = 0;
    for (int p = 0; p < PROBES; ++p) {
        const size_t r = (size_t)p * (ROWS - 1) / (PROBES - 1);
        const void *w = j->w + r*j->w_stride;
        for (int b = 0; b < BATCH; ++b) {
            float got = NAN;
            double mass = 0;
            j->format->dot(COLS, &got, 0, w, 0, j->y[b], 0, 1);
            const double expected = k == IQ1 || k == IQ2 ? reference_dot(k == IQ1 ? 1 : 2, w, j->y[b], COLS/QK_K)
                                                        : dense_dot(k, w, j->y[b], COLS, &mass);
            const double err = fabs(got - expected);
            const double tol = (k == IQ1 || k == IQ2 ? 0.0001 : 0.002) + 3e-6*fabs(expected);
            if (!isfinite(got) || err > tol) {
                const double total_bound = 1e-5 + 24*FLT_EPSILON*mass;
                double split;
                if (k != Q6 || !isfinite(got) || err > total_bound ||
                    q6_check_split(j, w, j->y[b], &split) || fabs(split - expected) > tol) {
                    fprintf(stderr, "FAIL reference %s row=%zu lane=%d got=%.12g expected=%.12g tol=%.12g\n",
                            j->format->name, r, b, (double)got, expected, tol);
                    return 1;
                }
                fprintf(stderr, "Q6_K split row=%zu lane=%d full_error=%.9g split_error=%.9g initial_tol=%.9g l1_bound=%.9g\n",
                        r, b, err, fabs(split - expected), tol, total_bound);
            }
            max_error = fmax(max_error, err);
        }
    }
    fprintf(stderr, "PASS %s: %d rows × %d independent reference comparisons; max_abs_error=%.9g\n",
            j->format->name, PROBES, BATCH, max_error);
    return 0;
}

static int affinity(int threads) {
    int ids[16] = {0};
    int actual = 0;
    #pragma omp parallel num_threads(threads)
    {
        ids[omp_get_thread_num()] = sched_getcpu();
        #pragma omp masked
        actual = omp_get_num_threads();
    }
    fprintf(stderr, "affinity requested=%d actual=%d:", threads, actual);
    int fail = actual != threads;
    for (int i = 0; i < actual; ++i) {
        fprintf(stderr, " %d", ids[i]);
        fail |= ids[i] != cpu_ids[i];
    }
    fputc('\n', stderr);
    return fail;
}

static void sweep(const struct job *j, int threads, int batch, float *restrict output) {
    const ggml_dot dot = j->format->dot;
    #pragma omp parallel for num_threads(threads) schedule(static)
    for (size_t r = 0; r < ROWS; ++r) {
        const void *w = j->w + r*j->w_stride;
        for (int b = 0; b < batch; ++b) dot(COLS, output + (size_t)b*ROWS + r, 0, w, 0, j->y[b], 0, 1);
    }
}

static uint64_t checksum(const float *v) {
    uint64_t h = UINT64_C(0xcbf29ce484222325);
    for (size_t r = 0; r < ROWS; ++r) {
        uint32_t bits;
        memcpy(&bits, v+r, sizeof(bits));
        h = (h ^ bits) * UINT64_C(0x100000001b3);
    }
    return h;
}

static int measure(const struct job *j, float *out) {
    uint64_t expected[BATCH] = {0};
    for (size_t ti = 0; ti < sizeof(counts)/sizeof(*counts); ++ti) {
        const int threads = counts[ti];
        sweep(j, threads, 1, out);
        for (int s = 1; s <= SAMPLES; ++s) {
            for (int m = 0; m < 2; ++m) {
                const int batch = ((s + m) % 2) ? 1 : BATCH;
                const double start = now();
                sweep(j, threads, batch, out);
                const double wall = now() - start;
                uint64_t h[BATCH];
                for (int b = 0; b < batch; ++b) {
                    h[b] = checksum(out + (size_t)b*ROWS);
                    if (ti == 0 && s == 1 && (batch == 1 || b > 0)) expected[b] = h[b];
                    if (h[b] != expected[b]) {
                        fprintf(stderr, "FAIL sweep checksum %s %d/%d/%d lane %d\n", j->format->name, threads, batch, s, b);
                        return 1;
                    }
                }
                printf("%s,%d,%d,%d,%d,%d,%zu,%.9f,%.6f,%.6f,%.6f,", j->format->name, threads, batch, s, ROWS, COLS,
                       ROWS*j->w_stride, wall, (double)ROWS*COLS*batch/wall/1e9, batch/wall, ROWS*j->w_stride/wall/1e9);
                for (int b = 0; b < batch; ++b) printf("%s%016" PRIx64, b ? ":" : "", h[b]);
                putchar('\n');
            }
        }
        if (fflush(stdout)) return 1;
    }
    return 0;
}

int main(void) {
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("avx512vnni") || !__builtin_cpu_supports("bmi2")) {
        fputs("this recorded build expects AVX2, AVX512VNNI and BMI2\n", stderr);
        return 1;
    }
    omp_set_dynamic(0);
    for (size_t i = 0; i < sizeof(counts)/sizeof(*counts); ++i) if (affinity(counts[i])) return 1;
    init_fp16();
    block_q8_K yk[BATCH][COLS/QK_K];
    block_q8_0 y0[BATCH][COLS/QK8_0];
    uint64_t state = UINT64_C(0x2b7931eb09a10b24);
    for (int b = 0; b < BATCH; ++b) {
        fill_q8(yk[b], COLS/QK_K, &state);
        activation_q8_0(y0[b], &state);
    }
    float *out = ram(BATCH * ROWS * sizeof(*out));
    memset(out, 0, BATCH * ROWS * sizeof(*out));
    puts("format,threads,batch,sample,rows,cols,weight_bytes,wall_s,gelem_s,vectors_s,weight_gb_s,checksums");
    if (fflush(stdout)) return 1;
    for (enum format k = IQ1; k <= Q8; ++k) {
        const size_t row_blocks = COLS / spec[k].block_elems;
        const size_t stride = row_blocks * spec[k].block_bytes;
        uint8_t *w = ram(ROWS * stride);
        struct job j = {&spec[k], w, stride, {0}};
        for (int b = 0; b < BATCH; ++b) j.y[b] = k == Q8 ? (const void *)y0[b] : (const void *)yk[b];
        fprintf(stderr, "case %s weights=%zu bytes (%.2f MiB), stride=%zu, activation=%zu bytes/input\n", spec[k].name,
                ROWS*stride, (double)(ROWS*stride)/1048576, stride, k == Q8 ? sizeof(y0[0]) : sizeof(yk[0]));
        weight_matrix(k, w, ROWS*row_blocks, UINT64_C(0x3bb54a986ee81230) + (unsigned)k);
        if (probes(k, &j) || measure(&j, out)) return 1;
        free(w);
    }
    free(out);
    struct rusage u;
    if (getrusage(RUSAGE_SELF, &u)) return 1;
    fprintf(stderr, "benchmark_cpu_user_s=%.6f benchmark_cpu_sys_s=%.6f peak_rss_KiB=%ld\n",
            seconds(u.ru_utime), seconds(u.ru_stime), u.ru_maxrss);
    return 0;
}
