#ifndef WAVE02_CPU_BENCH_H
#define WAVE02_CPU_BENCH_H

#include <stddef.h>
#include <stdint.h>

#define GGML_COMMON_DECL_C
#define GGML_COMMON_IMPL_C
#include "ggml-common.h"

_Static_assert(sizeof(block_iq1_s) == 50 && offsetof(block_iq1_s, qh) == 34, "IQ1_S layout");
_Static_assert(sizeof(block_iq2_xxs) == 66 && offsetof(block_iq2_xxs, qs) == 2, "IQ2_XXS layout");
_Static_assert(sizeof(block_q8_K) == 292 && offsetof(block_q8_K, bsums) == 260, "Q8_K layout");
_Static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__, "requires little endian");

typedef float (*dot_fn)(const void *, const block_q8_K *, size_t);
uint64_t read_sum(const uint64_t *p, size_t n);
float iq1_avx2(const void *x, const block_q8_K *y, size_t n);
float iq2_avx2(const void *x, const block_q8_K *y, size_t n);
float iq1_vnni512(const void *x, const block_q8_K *y, size_t n);
float iq2_vnni512(const void *x, const block_q8_K *y, size_t n);

uint64_t random_word(uint64_t *state);
void fill_iq(block_iq1_s *, block_iq2_xxs *, size_t, uint64_t *);
void fill_q8(block_q8_K *, size_t, uint64_t *);
double reference_dot(int iq, const void *x, const block_q8_K *y, size_t n);
int check_dot(const char *, double, double, size_t);
int selfcheck(void);

#endif
