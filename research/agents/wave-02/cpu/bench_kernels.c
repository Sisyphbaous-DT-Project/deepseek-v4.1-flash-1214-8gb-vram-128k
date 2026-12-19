#include "bench.h"

#include <immintrin.h>
#include <string.h>

__attribute__((noipa)) uint64_t read_sum(const uint64_t *p, size_t n) {
    __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0;
    const size_t wide = n & ~(size_t)15;
    for (size_t i = 0; i < wide; i += 16) {
        a0 = _mm256_add_epi64(a0, _mm256_loadu_si256((const __m256i_u *)(p+i)));
        a1 = _mm256_add_epi64(a1, _mm256_loadu_si256((const __m256i_u *)(p+i+4)));
        a2 = _mm256_add_epi64(a2, _mm256_loadu_si256((const __m256i_u *)(p+i+8)));
        a3 = _mm256_add_epi64(a3, _mm256_loadu_si256((const __m256i_u *)(p+i+12)));
    }
    const __m256i all = _mm256_add_epi64(_mm256_add_epi64(a0, a1), _mm256_add_epi64(a2, a3));
    uint64_t sum = (uint64_t)_mm256_extract_epi64(all, 0) + (uint64_t)_mm256_extract_epi64(all, 1)
                 + (uint64_t)_mm256_extract_epi64(all, 2) + (uint64_t)_mm256_extract_epi64(all, 3);
    for (size_t i = wide; i < n; ++i) sum += p[i];
    return sum;
}

static inline float fp16(uint16_t bits) {
    _Float16 f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static inline int hsum32(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    return _mm_cvtsi128_si32(_mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(0, 1, 2, 3))));
}

static inline __m256i q8_group(const block_q8_K *y, size_t g) {
    return _mm256_loadu_si256((const __m256i_u *)(y->qs + 32*g));
}

static inline __m256i iq1_group(const block_iq1_s *a, size_t g) {
    const unsigned h = a->qh[g];
    const uint8_t *q = a->qs + 4*g;
    const __m256i packed = _mm256_set_epi64x(
        (int64_t)iq1s_grid[q[3] | (((h >> 9) & 7u) << 8)],
        (int64_t)iq1s_grid[q[2] | (((h >> 6) & 7u) << 8)],
        (int64_t)iq1s_grid[q[1] | (((h >> 3) & 7u) << 8)],
        (int64_t)iq1s_grid[q[0] | ((h & 7u) << 8)]);
    return _mm256_add_epi8(packed, _mm256_set1_epi8(1));
}

static inline int iq1_adjust(const block_iq1_s *a, const block_q8_K *y, size_t g, int sum) {
    const unsigned h = a->qh[g];
    const int ysum = y->bsums[2*g] + y->bsums[2*g+1];
    const int offset = (h & 0x8000u) ? -9 : -7;
    return (8*sum + offset*ysum) * (int)(1 + 2*((h >> 12) & 7u));
}

static inline __m256i iq2_group(const block_iq2_xxs *b, size_t g, uint32_t *meta) {
    const uint8_t *p = (const uint8_t *)&b->qs[4*g];
    memcpy(meta, p+4, sizeof(*meta));
    return _mm256_set_epi64x((int64_t)iq2xxs_grid[p[3]], (int64_t)iq2xxs_grid[p[2]],
                             (int64_t)iq2xxs_grid[p[1]], (int64_t)iq2xxs_grid[p[0]]);
}

static inline __m256i iq2_apply_signs(__m256i q, uint32_t meta) {
    const __m256i signs = _mm256_set_epi64x(ksigns_iq2xs[(meta >> 21) & 127], ksigns_iq2xs[(meta >> 14) & 127],
                                          ksigns_iq2xs[(meta >> 7) & 127], ksigns_iq2xs[meta & 127]);
    const __m256i index = _mm256_set_epi64x(INT64_C(0x0808080808080808), 0, INT64_C(0x0808080808080808), 0);
    const __m256i bits = _mm256_set1_epi64x((int64_t)UINT64_C(0x8040201008040201));
    const __m256i absent = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(signs, index), bits), _mm256_setzero_si256());
    const __m256i factors = _mm256_or_si256(_mm256_andnot_si256(absent, _mm256_set1_epi8(-1)), _mm256_set1_epi8(1));
    return _mm256_sign_epi8(q, factors);
}

static inline int iq2_scale(uint32_t meta) {
    return 1 + 2*(int)(meta >> 28);
}

static inline int dot_avx2(__m256i u, __m256i s) {
    // Fragment magnitudes are at most 43, so paired sums fit signed 16-bit.
    return hsum32(_mm256_madd_epi16(_mm256_maddubs_epi16(u, s), _mm256_set1_epi16(1)));
}

static inline __m512i pair(__m256i lo, __m256i hi) {
    return _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
}

__attribute__((noipa)) float iq1_avx2(const void *x, const block_q8_K *y, size_t n) {
    const block_iq1_s *a = x;
    float out = 0;
    for (size_t i = 0; i < n; ++i) {
        int acc = 0;
        for (size_t g = 0; g < 8; ++g) {
            acc += iq1_adjust(a+i, y+i, g, dot_avx2(iq1_group(a+i, g), q8_group(y+i, g)));
        }
        out += (float)acc * (fp16(a[i].d) * y[i].d * 0.125f);
    }
    return out;
}

__attribute__((noipa)) float iq2_avx2(const void *x, const block_q8_K *y, size_t n) {
    const block_iq2_xxs *b = x;
    float out = 0;
    for (size_t i = 0; i < n; ++i) {
        int acc = 0;
        for (size_t g = 0; g < 8; ++g) {
            uint32_t meta;
            const __m256i u = iq2_group(b+i, g, &meta);
            acc += iq2_scale(meta) * dot_avx2(u, iq2_apply_signs(q8_group(y+i, g), meta));
        }
        out += (float)acc * (fp16(b[i].d) * y[i].d * 0.125f);
    }
    return out;
}

__attribute__((noipa)) float iq1_vnni512(const void *x, const block_q8_K *y, size_t n) {
    const block_iq1_s *a = x;
    float out = 0;
    for (size_t i = 0; i < n; ++i) {
        int acc = 0;
        for (size_t g = 0; g < 8; g += 2) {
            const __m512i dp = _mm512_dpbusd_epi32(_mm512_setzero_si512(),
                pair(iq1_group(a+i, g), iq1_group(a+i, g+1)), pair(q8_group(y+i, g), q8_group(y+i, g+1)));
            acc += iq1_adjust(a+i, y+i, g, hsum32(_mm512_castsi512_si256(dp)));
            acc += iq1_adjust(a+i, y+i, g+1, hsum32(_mm512_extracti64x4_epi64(dp, 1)));
        }
        out += (float)acc * (fp16(a[i].d) * y[i].d * 0.125f);
    }
    return out;
}

__attribute__((noipa)) float iq2_vnni512(const void *x, const block_q8_K *y, size_t n) {
    const block_iq2_xxs *b = x;
    float out = 0;
    for (size_t i = 0; i < n; ++i) {
        int acc = 0;
        for (size_t g = 0; g < 8; g += 2) {
            uint32_t m0, m1;
            const __m256i u0 = iq2_group(b+i, g, &m0), u1 = iq2_group(b+i, g+1, &m1);
            const __m512i dp = _mm512_dpbusd_epi32(_mm512_setzero_si512(), pair(u0, u1),
                pair(iq2_apply_signs(q8_group(y+i, g), m0), iq2_apply_signs(q8_group(y+i, g+1), m1)));
            acc += iq2_scale(m0) * hsum32(_mm512_castsi512_si256(dp));
            acc += iq2_scale(m1) * hsum32(_mm512_extracti64x4_epi64(dp, 1));
        }
        out += (float)acc * (fp16(b[i].d) * y[i].d * 0.125f);
    }
    return out;
}
