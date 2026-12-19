#include "bench.h"

#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

#ifdef RED_TEST
#pragma weak read_sum
#pragma weak iq1_avx2
#pragma weak iq2_avx2
#pragma weak iq1_vnni512
#pragma weak iq2_vnni512
#endif

uint64_t random_word(uint64_t *state) {
    uint64_t v = (*state += UINT64_C(0x9e3779b97f4a7c15));
    v = (v ^ (v >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    v = (v ^ (v >> 27)) * UINT64_C(0x94d049bb133111eb);
    return v ^ (v >> 31);
}

void fill_iq(block_iq1_s *x1, block_iq2_xxs *x2, size_t n, uint64_t *rng) {
    static const uint16_t scales[] = {0x2800, 0x2900, 0x2c00, 0xa800};
    for (size_t i = 0; i < n; ++i) {
        x1[i].d = scales[random_word(rng) & 3];
        x2[i].d = scales[random_word(rng) & 3];
        for (size_t g = 0; g < 8; ++g) {
            x1[i].qh[g] = (uint16_t)random_word(rng);
            for (size_t k = 0; k < 4; ++k) {
                x1[i].qs[4*g+k] = (uint8_t)random_word(rng);
                x2[i].qs[4*g+k] = (uint16_t)random_word(rng);
            }
        }
    }
}

void fill_q8(block_q8_K *y, size_t n, uint64_t *rng) {
    static const float scales[] = {0.015625f, 0.03125f, -0.03125f, 0.046875f};
    for (size_t i = 0; i < n; ++i) {
        y[i].d = scales[random_word(rng) & 3];
        for (size_t g = 0; g < 16; ++g) {
            int sum = 0;
            for (size_t k = 0; k < 16; ++k) {
                const int q = (int)(random_word(rng) % 255) - 127;
                y[i].qs[16*g+k] = (int8_t)q;
                sum += q;
            }
            y[i].bsums[g] = (int16_t)sum;
        }
    }
}

static double half_ref(const uint8_t *p) {
    const unsigned u = p[0] + 256u*p[1];
    const int exponent = (int)((u / 1024) & 31u);
    const double magnitude = exponent ? ldexp(1024u + (u & 1023u), exponent - 25)
                                      : ldexp(u & 1023u, -24);
    return u >= 32768 ? -magnitude : magnitude;
}

static void decode_iq1(const uint8_t *raw, double out[256]) {
    const double d = half_ref(raw);
    for (unsigned i = 0; i < 256; ++i) {
        const unsigned g = i / 32;
        const unsigned a = raw[34 + 2*g] + 256u*raw[35 + 2*g];
        const unsigned high = (a / (1u << (3*((i/8)%4)))) % 8;
        const unsigned code = raw[2 + i/8] + 256*high;
        const unsigned b = (iq1s_grid[code] >> (8*(i%8))) & 255;
        const int level = b == 255 ? -1 : (int)b;
        const double offset = a >= 32768 ? -0.125 : 0.125;
        out[i] = d * (1 + 2*((a / 4096) % 8)) * (level + offset);
    }
}

static unsigned bit_at(const uint8_t *p, unsigned i) {
    return (p[i/8] >> (i%8)) & 1u;
}

static void decode_iq2(const uint8_t *raw, double out[256]) {
    const double d = half_ref(raw);
    for (unsigned g = 0; g < 8; ++g) {
        const uint8_t *p = raw + 2 + 8*g;
        const double d32 = d * (0.5 + (p[7] / 16)) / 4;
        for (unsigned l = 0; l < 4; ++l) {
            const uint64_t levels = iq2xxs_grid[p[l]];
            unsigned parity = 0;
            for (unsigned k = 0; k < 8; ++k) {
                const unsigned neg = k < 7 ? bit_at(p+4, 7*l+k) : parity;
                parity ^= neg;
                out[32*g+8*l+k] = (neg ? -d32 : d32) * ((levels >> (8*k)) & 255);
            }
        }
    }
}

double reference_dot(int iq, const void *x, const block_q8_K *y, size_t n) {
    const size_t stride = iq == 1 ? 50 : 66;
    const uint8_t *raw = x;
    double sum = 0;
    for (size_t i = 0; i < n; ++i) {
        double unpacked[256];
        if (iq == 1) decode_iq1(raw + stride*i, unpacked);
        else         decode_iq2(raw + stride*i, unpacked);
        for (size_t k = 0; k < 256; ++k) sum += unpacked[k] * ((double)y[i].d * y[i].qs[k]);
    }
    return sum;
}

int check_dot(const char *name, double actual, double expected, size_t row) {
    if (!isfinite(actual) || fabs(actual - expected) > 0.00002 + 0.000002*fabs(expected)) {
        fprintf(stderr, "FAIL %s row %zu: got %.12g expected %.12g\n", name, row, actual, expected);
        return 1;
    }
    return 0;
}

int selfcheck(void) {
#ifdef RED_TEST
    if (!read_sum || !iq1_avx2 || !iq2_avx2 || !iq1_vnni512 || !iq2_vnni512) {
        fputs("FAIL: stream and four IQ kernels are missing\n", stderr);
        return 1;
    }
#endif
    uint64_t rng = UINT64_C(0xcbb0efb5beaf1234);
    _Alignas(64) uint64_t data[128], expected_sum = 0;
    for (size_t i = 0; i < 128; ++i) {
        data[i] = random_word(&rng);
        if (i >= 1 && i < 97) expected_sum += data[i];
    }
    if (read_sum(data + 1, 96) != expected_sum || read_sum(data, 0) != 0) {
        fputs("FAIL: streaming modulo-2^64 sum / empty slice\n", stderr);
        return 1;
    }
    enum { N = 64 };
    block_iq1_s a[N];
    block_iq2_xxs b[N];
    block_q8_K y[N];
    fill_iq(a, b, N, &rng);
    fill_q8(y, N, &rng);
    memset(&a[0], 0, sizeof(a[0]));
    memset(&b[0], 0, sizeof(b[0]));
    a[0].d = b[0].d = 0x3c00;
    y[0].d = 0.5f;
    memset(y[0].qs, 1, sizeof(y[0].qs));
    for (size_t g = 0; g < 16; ++g) y[0].bsums[g] = 16;
    if (reference_dot(1, a, y, 1) != -112 || reference_dot(2, b, y, 1) != 128) {
        fputs("FAIL: hand-calculated fixture disagrees with reference decoder\n", stderr);
        return 1;
    }
    const struct { const char *name; int iq; dot_fn fn; } kernels[] = {
        {"IQ1_S AVX2", 1, iq1_avx2}, {"IQ1_S VNNI512", 1, iq1_vnni512},
        {"IQ2_XXS AVX2", 2, iq2_avx2}, {"IQ2_XXS VNNI512", 2, iq2_vnni512},
    };
    for (size_t pass = 0; pass < 2; ++pass) {
        if (pass) {
            for (size_t i = 0; i < N; ++i) {
                a[i].d = b[i].d = (i & 1) ? 0x8001 : 0x2c00;
                for (size_t g = 0; g < 8; ++g) {
                    unsigned hi = 0;
                    for (size_t k = 0; k < 4; ++k) {
                        const unsigned index = (unsigned)(32*i + 4*g + k);
                        a[i].qs[4*g+k] = (uint8_t)index;
                        hi |= (index >> 8) << (3*k);
                    }
                    a[i].qh[g] = (uint16_t)(hi | ((i+g)%16 << 12));
                }
            }
        }
        for (size_t j = 0; j < sizeof(kernels)/sizeof(kernels[0]); ++j) {
            const int iq = kernels[j].iq;
            for (size_t i = 0; i < N; ++i) {
                const void *x = iq == 1 ? (const void *)&a[i] : (const void *)&b[i];
                if (check_dot(kernels[j].name, kernels[j].fn(x, &y[i], 1), reference_dot(iq, x, &y[i], 1), i)) return 1;
            }
            const void *x = iq == 1 ? (const void *)a : (const void *)b;
            if (check_dot(kernels[j].name, kernels[j].fn(x, y, 16), reference_dot(iq, x, y, 16), 0)) return 1;
        }
    }
    fputs("PASS: stream sum, hand fixtures, individual blocks, 16-block rows, all IQ1 grid indices\n", stderr);
    return 0;
}

#ifdef RED_TEST
int main(void) { return selfcheck(); }
#endif
