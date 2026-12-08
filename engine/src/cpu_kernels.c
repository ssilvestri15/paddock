/* CPU dot-product kernels: ggml weight blocks (Q4_K, Q5_K, IQ4_XS, Q8_0) against
 * int8 activations, using AVX-VNNI (vpdpbusd) on Meteor Lake. Block layouts follow ggml (MIT). */
#include "cpu_kernels.h"
#include "gguf.h"
#include "util.h"
#include <immintrin.h>

static const int8_t kvalues_iq4nl[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };

void q8k_quantize(const float *x, q8k_block *y, uint64_t n) {
    for (uint64_t b = 0; b < n / 256; b++, x += 256, y++) {
        float amax = 0.0f;
        for (int i = 0; i < 256; i++) { const float a = fabsf(x[i]); if (a > amax) amax = a; }
        if (amax == 0.0f) { memset(y, 0, sizeof(*y)); continue; }
        const float id = 127.0f / amax;
        y->d = amax / 127.0f;
        for (int g = 0; g < 8; g++) {
            int s = 0;
            for (int i = 0; i < 32; i++) {
                int v = (int)lrintf(x[g * 32 + i] * id);
                if (v > 127) v = 127;
                if (v < -127) v = -127;
                y->qs[g * 32 + i] = (int8_t)v;
                s += v;
            }
            y->bsums[g] = (int16_t)s;
        }
    }
}

void q8k_dequantize(const q8k_block *x, float *y, uint64_t n) {
    for (uint64_t b = 0; b < n / 256; b++, x++)
        for (int i = 0; i < 256; i++) *y++ = x->d * (float)x->qs[i];
}

static inline void scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) { *d = q[j] & 63; *m = q[j + 4] & 63; }
    else { *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

/* ---------------- scalar references ---------------- */

static float dot_q4k_scalar(const uint8_t *p, const q8k_block *x, uint64_t nb) {
    double total = 0.0;
    for (uint64_t b = 0; b < nb; b++, p += 144, x++) {
        const float d = q4e_f16_to_f32(q4e_rd16(p)), dmin = q4e_f16_to_f32(q4e_rd16(p + 2));
        const uint8_t *sc = p + 4, *q = p + 16;
        int32_t sumi = 0, summ = 0;
        for (int j = 0; j < 4; j++) {
            uint8_t s1, m1, s2, m2;
            scale_min_k4(2 * j, sc, &s1, &m1);
            scale_min_k4(2 * j + 1, sc, &s2, &m2);
            int32_t a = 0, c = 0;
            for (int l = 0; l < 32; l++) {
                a += (q[32 * j + l] & 0xF) * x->qs[64 * j + l];
                c += (q[32 * j + l] >> 4) * x->qs[64 * j + 32 + l];
            }
            sumi += s1 * a + s2 * c;
            summ += m1 * x->bsums[2 * j] + m2 * x->bsums[2 * j + 1];
        }
        total += (double)x->d * ((double)d * sumi - (double)dmin * summ);
    }
    return (float)total;
}

static float dot_q5k_scalar(const uint8_t *p, const q8k_block *x, uint64_t nb) {
    double total = 0.0;
    for (uint64_t b = 0; b < nb; b++, p += 176, x++) {
        const float d = q4e_f16_to_f32(q4e_rd16(p)), dmin = q4e_f16_to_f32(q4e_rd16(p + 2));
        const uint8_t *sc = p + 4, *qh = p + 16, *q = p + 48;
        int32_t sumi = 0, summ = 0;
        for (int j = 0; j < 4; j++) {
            uint8_t s1, m1, s2, m2;
            scale_min_k4(2 * j, sc, &s1, &m1);
            scale_min_k4(2 * j + 1, sc, &s2, &m2);
            int32_t a = 0, c = 0;
            for (int l = 0; l < 32; l++) {
                const int lo = (q[32 * j + l] & 0xF) | (((qh[l] >> (2 * j)) & 1) << 4);
                const int hi = (q[32 * j + l] >> 4) | (((qh[l] >> (2 * j + 1)) & 1) << 4);
                a += lo * x->qs[64 * j + l];
                c += hi * x->qs[64 * j + 32 + l];
            }
            sumi += s1 * a + s2 * c;
            summ += m1 * x->bsums[2 * j] + m2 * x->bsums[2 * j + 1];
        }
        total += (double)x->d * ((double)d * sumi - (double)dmin * summ);
    }
    return (float)total;
}

static float dot_iq4xs_scalar(const uint8_t *p, const q8k_block *x, uint64_t nb) {
    double total = 0.0;
    for (uint64_t b = 0; b < nb; b++, p += 136, x++) {
        const float d = q4e_f16_to_f32(q4e_rd16(p));
        const uint16_t sh = q4e_rd16(p + 2);
        const uint8_t *sl = p + 4, *qs = p + 8;
        int32_t sumi = 0;
        for (int ib = 0; ib < 8; ib++) {
            const int ls = ((sl[ib / 2] >> 4 * (ib % 2)) & 0xF) | (((sh >> 2 * ib) & 3) << 4);
            int32_t a = 0;
            for (int j = 0; j < 16; j++) {
                a += kvalues_iq4nl[qs[16 * ib + j] & 0xF] * x->qs[32 * ib + j];
                a += kvalues_iq4nl[qs[16 * ib + j] >> 4] * x->qs[32 * ib + 16 + j];
            }
            sumi += (ls - 32) * a;
        }
        total += (double)x->d * d * sumi;
    }
    return (float)total;
}

/* Q8_0 rows (32-element blocks of 34 bytes) against q8k activations. */
static float dot_q8_0_scalar(const uint8_t *p, const q8k_block *x, uint64_t nb) {
    double total = 0.0;
    for (uint64_t b = 0; b < nb; b++, x++) {
        double acc = 0.0;
        for (int g = 0; g < 8; g++, p += 34) {
            const float d = q4e_f16_to_f32(q4e_rd16(p));
            const int8_t *qs = (const int8_t *)(p + 2);
            int32_t a = 0;
            for (int l = 0; l < 32; l++) a += qs[l] * x->qs[32 * g + l];
            acc += (double)d * a;
        }
        total += acc * x->d;
    }
    return (float)total;
}

/* ---------------- AVX2 + AVX-VNNI ----------------
 * Weights are consumed in place (no repacking). Activations for IQ4_XS are reordered
 * once per call by q4e_prepare_x so each 256-bit weight load needs no lane permute. */

static inline float f16(const uint8_t *p) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(q4e_rd16(p)))); }

static inline float hsum_ps(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

static inline float hsum_ps128(__m128 s) {
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

/* The 12 packed scale bytes of a K-quant super-block -> 8 scales then 8 mins (as ggml). */
static inline __m128i kq_unpack(const uint8_t *sc) {
    uint32_t u[4];
    memcpy(u, sc, 12);
    u[3] = ((u[2] >> 4) & 0x0f0f0f0f) | (((u[1] >> 6) & 0x03030303) << 4);
    const uint32_t a = u[1] & 0x3f3f3f3f;
    u[1] = (u[2] & 0x0f0f0f0f) | (((u[0] >> 6) & 0x03030303) << 4);
    u[2] = a;
    u[0] &= 0x3f3f3f3f;
    return _mm_loadu_si128((const __m128i *)u);
}

/* Byte shuffles that broadcast int16 scale k to all 16 lanes. */
static inline __m256i scale_k(__m256i scales, int k) {
    return _mm256_shuffle_epi8(scales, _mm256_set1_epi16((short)((2 * k) | ((2 * k + 1) << 8))));
}

static float dot_q4k_vnni(const uint8_t *p, const q8k_block *x, uint64_t nb) {
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    __m256 acc = _mm256_setzero_ps();
    __m128 accm = _mm_setzero_ps();
    for (uint64_t b = 0; b < nb; b++, p += 144, x++) {
        const float d = f16(p) * x->d, dmin = f16(p + 2) * x->d;
        const __m256i ms = _mm256_cvtepu8_epi16(kq_unpack(p + 4));
        const __m128i prod = _mm_madd_epi16(_mm256_extracti128_si256(ms, 1), _mm_loadu_si128((const __m128i *)x->bsums));
        accm = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod), accm);
        const __m256i scales = _mm256_broadcastsi128_si256(_mm256_castsi256_si128(ms));
        const uint8_t *q = p + 16;
        __m256i sumi = _mm256_setzero_si256();
        for (int j = 0; j < 4; j++) {
            const __m256i qv = _mm256_loadu_si256((const __m256i *)(q + 32 * j));
            const __m256i lo = _mm256_and_si256(qv, m4);
            const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(qv, 4), m4);
            const __m256i plo = _mm256_maddubs_epi16(lo, _mm256_loadu_si256((const __m256i *)(x->qs + 64 * j)));
            const __m256i phi = _mm256_maddubs_epi16(hi, _mm256_loadu_si256((const __m256i *)(x->qs + 64 * j + 32)));
            sumi = _mm256_dpwssd_avx_epi32(sumi, plo, scale_k(scales, 2 * j));
            sumi = _mm256_dpwssd_avx_epi32(sumi, phi, scale_k(scales, 2 * j + 1));
        }
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
    }
    return hsum_ps(acc) - hsum_ps128(accm);
}

static float dot_iq4xs_vnni(const uint8_t *p, const q8k_block *x, uint64_t nb);
static float dot_q5k_vnni(const uint8_t *p, const q8k_block *x, uint64_t nb);
static float dot_q8_0_vnni(const uint8_t *p, const q8k_block *x, uint64_t nb);

/* One Q4_K super-block: adds d*sumi to acc and dmin*mins to accm. */
static inline void q4k_block(const uint8_t *p, const q8k_block *x, __m256 *acc, __m128 *accm) {
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const float d = f16(p) * x->d, dmin = f16(p + 2) * x->d;
    const __m256i ms = _mm256_cvtepu8_epi16(kq_unpack(p + 4));
    const __m128i prod = _mm_madd_epi16(_mm256_extracti128_si256(ms, 1), _mm_loadu_si128((const __m128i *)x->bsums));
    *accm = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod), *accm);
    const __m256i scales = _mm256_broadcastsi128_si256(_mm256_castsi256_si128(ms));
    const uint8_t *q = p + 16;
    __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
    for (int j = 0; j < 4; j++) {
        const __m256i qv = _mm256_loadu_si256((const __m256i *)(q + 32 * j));
        const __m256i lo = _mm256_and_si256(qv, m4);
        const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(qv, 4), m4);
        s0 = _mm256_dpwssd_avx_epi32(s0, _mm256_maddubs_epi16(lo, _mm256_loadu_si256((const __m256i *)(x->qs + 64 * j))), scale_k(scales, 2 * j));
        s1 = _mm256_dpwssd_avx_epi32(s1, _mm256_maddubs_epi16(hi, _mm256_loadu_si256((const __m256i *)(x->qs + 64 * j + 32))), scale_k(scales, 2 * j + 1));
    }
    *acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(s0, s1)), *acc);
}

/* Two rows `stride` bytes apart, sharing the activation. */
static void dot2_q4k_vnni(const uint8_t *p, uint64_t stride, const q8k_block *x, uint64_t nb, float *out) {
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m128 m0 = _mm_setzero_ps(), m1 = _mm_setzero_ps();
    for (uint64_t b = 0; b < nb; b++) {
        q4k_block(p + b * 144, x + b, &a0, &m0);
        q4k_block(p + stride + b * 144, x + b, &a1, &m1);
    }
    /* [a0 - m0, a1 - m1] reduced together */
    __m128 r0 = _mm_sub_ps(_mm_add_ps(_mm256_castps256_ps128(a0), _mm256_extractf128_ps(a0, 1)), m0);
    __m128 r1 = _mm_sub_ps(_mm_add_ps(_mm256_castps256_ps128(a1), _mm256_extractf128_ps(a1, 1)), m1);
    __m128 h = _mm_hadd_ps(r0, r1);
    h = _mm_hadd_ps(h, h);
    out[0] = _mm_cvtss_f32(h);
    out[1] = _mm_cvtss_f32(_mm_shuffle_ps(h, h, 1));
}

static void dot2_generic(q4e_dot_fn f, const uint8_t *p, uint64_t stride, const q8k_block *x, uint64_t nb, float *out) {
    out[0] = f(p, x, nb); out[1] = f(p + stride, x, nb);
}
static void dot2_iq4xs(const uint8_t *p, uint64_t stride, const q8k_block *x, uint64_t nb, float *out) { dot2_generic(dot_iq4xs_vnni, p, stride, x, nb, out); }
static void dot2_q5k(const uint8_t *p, uint64_t stride, const q8k_block *x, uint64_t nb, float *out);
static void dot2_q8_0(const uint8_t *p, uint64_t stride, const q8k_block *x, uint64_t nb, float *out);

static float dot_q5k_vnni(const uint8_t *p, const q8k_block *x, uint64_t nb) {
    const __m256i m4 = _mm256_set1_epi8(0x0F), b4 = _mm256_set1_epi8(0x10);
    __m256 acc = _mm256_setzero_ps();
    __m128 accm = _mm_setzero_ps();
    for (uint64_t b = 0; b < nb; b++, p += 176, x++) {
        const float d = f16(p) * x->d, dmin = f16(p + 2) * x->d;
        const __m256i ms = _mm256_cvtepu8_epi16(kq_unpack(p + 4));
        const __m128i prod = _mm_madd_epi16(_mm256_extracti128_si256(ms, 1), _mm_loadu_si128((const __m128i *)x->bsums));
        accm = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod), accm);
        const __m256i scales = _mm256_broadcastsi128_si256(_mm256_castsi256_si128(ms));
        __m256i qh = _mm256_loadu_si256((const __m256i *)(p + 16));
        const uint8_t *q = p + 48;
        __m256i sumi = _mm256_setzero_si256();
        for (int j = 0; j < 4; j++) {
            const __m256i qv = _mm256_loadu_si256((const __m256i *)(q + 32 * j));
            /* qh bit 2j -> bit 4 of the low nibble, bit 2j+1 -> bit 4 of the high nibble */
            const __m256i lo = _mm256_or_si256(_mm256_and_si256(qv, m4), _mm256_and_si256(_mm256_slli_epi16(qh, 4), b4));
            const __m256i hi = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qv, 4), m4), _mm256_and_si256(_mm256_slli_epi16(qh, 3), b4));
            qh = _mm256_srli_epi16(qh, 2);
            const __m256i plo = _mm256_maddubs_epi16(lo, _mm256_loadu_si256((const __m256i *)(x->qs + 64 * j)));
            const __m256i phi = _mm256_maddubs_epi16(hi, _mm256_loadu_si256((const __m256i *)(x->qs + 64 * j + 32)));
            sumi = _mm256_dpwssd_avx_epi32(sumi, plo, scale_k(scales, 2 * j));
            sumi = _mm256_dpwssd_avx_epi32(sumi, phi, scale_k(scales, 2 * j + 1));
        }
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
    }
    return hsum_ps(acc) - hsum_ps128(accm);
}

/* IQ4_XS: unsigned table (kvalues + 128) so vpdpbusd takes the weights directly;
 * the +128 offset is removed with the per-32 activation sums. x must be prepared:
 * per sub-block pair (2p, 2p+1) the 64 bytes hold [a[0:16] b[0:16] a[16:32] b[16:32]]. */
static float dot_iq4xs_vnni(const uint8_t *p, const q8k_block *x, uint64_t nb) {
    /* Sub-block order after the hadd tree: [0 2 4 6 | 1 3 5 7]; scales and sums follow it. */
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i tbl = _mm256_setr_epi8(1, 24, 45, 63, 79, 93, 106, 118, (char)129, (char)141, (char)153, (char)166, (char)181, (char)197, (char)217, (char)241,
                                         1, 24, 45, 63, 79, 93, 106, 118, (char)129, (char)141, (char)153, (char)166, (char)181, (char)197, (char)217, (char)241);
    const __m256i shifts = _mm256_setr_epi32(0, 4, 8, 12, 2, 6, 10, 14);
    const __m256i bperm = _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7);
    const __m256i c32 = _mm256_set1_epi32(32), c3 = _mm256_set1_epi32(3);
    const __m128i m4s = _mm_set1_epi8(0x0F);
    __m256 acc = _mm256_setzero_ps();
    for (uint64_t b = 0; b < nb; b++, p += 136, x++) {
        const float d = f16(p) * x->d;
        const __m128i slv = _mm_cvtsi32_si128(*(const int32_t *)(p + 4));
        const __m128i nib = _mm_unpacklo_epi32(_mm_and_si128(slv, m4s), _mm_and_si128(_mm_srli_epi16(slv, 4), m4s));
        const __m256i hib = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(q4e_rd16(p + 2)), shifts), c3);
        const __m256i ls = _mm256_sub_epi32(_mm256_or_si256(_mm256_cvtepu8_epi32(nib), _mm256_slli_epi32(hib, 4)), c32);
        const __m256i bs = _mm256_permutevar8x32_epi32(_mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i *)x->bsums)), bperm);
        const uint8_t *qs = p + 8;
        __m256i P[4];
        for (int pr = 0; pr < 4; pr++) {
            const __m256i qv = _mm256_loadu_si256((const __m256i *)(qs + 32 * pr));
            const __m256i wlo = _mm256_shuffle_epi8(tbl, _mm256_and_si256(qv, m4));
            const __m256i whi = _mm256_shuffle_epi8(tbl, _mm256_and_si256(_mm256_srli_epi16(qv, 4), m4));
            __m256i s = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), wlo, _mm256_loadu_si256((const __m256i *)(x->qs + 64 * pr)));
            P[pr] = _mm256_dpbusd_avx_epi32(s, whi, _mm256_loadu_si256((const __m256i *)(x->qs + 64 * pr + 32)));
        }
        const __m256i h = _mm256_hadd_epi32(_mm256_hadd_epi32(P[0], P[1]), _mm256_hadd_epi32(P[2], P[3]));
        const __m256i sumi = _mm256_mullo_epi32(ls, _mm256_sub_epi32(h, _mm256_slli_epi32(bs, 7)));
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
    }
    return hsum_ps(acc);
}

static float dot_q8_0_vnni(const uint8_t *p, const q8k_block *x, uint64_t nb) {
    __m256 acc = _mm256_setzero_ps();
    for (uint64_t b = 0; b < nb; b++, x++) {
        __m256 accb = _mm256_setzero_ps();
        for (int g = 0; g < 8; g++, p += 34) {
            const __m256i w = _mm256_loadu_si256((const __m256i *)(p + 2));
            const __m256i xv = _mm256_loadu_si256((const __m256i *)(x->qs + 32 * g));
            const __m256i pr = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), _mm256_sign_epi8(w, w), _mm256_sign_epi8(xv, w));
            accb = _mm256_fmadd_ps(_mm256_set1_ps(f16(p)), _mm256_cvtepi32_ps(pr), accb);
        }
        acc = _mm256_fmadd_ps(_mm256_set1_ps(x->d), accb, acc);
    }
    return hsum_ps(acc);
}

static void dot2_q5k(const uint8_t *p, uint64_t stride, const q8k_block *x, uint64_t nb, float *out) { dot2_generic(dot_q5k_vnni, p, stride, x, nb, out); }
static void dot2_q8_0(const uint8_t *p, uint64_t stride, const q8k_block *x, uint64_t nb, float *out) { dot2_generic(dot_q8_0_vnni, p, stride, x, nb, out); }

q4e_dot2_fn q4e_dot2_for(uint32_t type) {
    switch (type) {
    case GG_Q4_K: return dot2_q4k_vnni;
    case GG_Q5_K: return dot2_q5k;
    case GG_IQ4_XS: return dot2_iq4xs;
    case GG_Q8_0: return dot2_q8_0;
    default: return NULL;
    }
}

int q4e_x_layout(uint32_t type) { return type == GG_IQ4_XS ? 1 : 0; }

void q4e_prepare_x(int layout, q8k_block *x, uint64_t nb) {
    if (layout != 1) return;
    for (uint64_t b = 0; b < nb; b++) {
        int8_t t[256];
        for (int pr = 0; pr < 4; pr++) {
            const int8_t *a = x[b].qs + 64 * pr, *c = a + 32;
            int8_t *o = t + 64 * pr;
            memcpy(o, a, 16); memcpy(o + 16, c, 16); memcpy(o + 32, a + 16, 16); memcpy(o + 48, c + 16, 16);
        }
        memcpy(x[b].qs, t, 256);
    }
}

q4e_dot_fn q4e_dot_scalar_for(uint32_t type) {
    switch (type) {
    case GG_Q4_K: return dot_q4k_scalar;
    case GG_Q5_K: return dot_q5k_scalar;
    case GG_IQ4_XS: return dot_iq4xs_scalar;
    case GG_Q8_0: return dot_q8_0_scalar;
    default: return NULL;
    }
}

q4e_dot_fn q4e_dot_for(uint32_t type) {
    switch (type) {
    case GG_Q4_K: return dot_q4k_vnni;
    case GG_Q5_K: return dot_q5k_vnni;
    case GG_IQ4_XS: return dot_iq4xs_vnni;
    case GG_Q8_0: return dot_q8_0_vnni;
    default: return NULL;
    }
}

/* ---------------- vector activation helpers ---------------- */

/* exp(x) for x in [-87, 88], ~1 ulp-ish relative error (Cephes polynomial). */
static inline __m256 exp_ps(__m256 x) {
    x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.0f)), _mm256_set1_ps(88.0f));
    const __m256 n = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693359375f), x);
    r = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.12194440e-4f), r);
    __m256 p = _mm256_set1_ps(1.9875691500e-4f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.3981999507e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3334519073e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1665795894e-2f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666665459e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000001201e-1f));
    p = _mm256_fmadd_ps(p, _mm256_mul_ps(r, r), _mm256_add_ps(r, _mm256_set1_ps(1.0f)));
    const __m256i e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(e));
}

/* One 256-value block from 32 floats per step in v[0..31] (8 vectors). */
static inline void q8k_block_avx(const __m256 v[32], q8k_block *y) {
    const __m256 sign = _mm256_set1_ps(-0.0f);
    __m256 mx = _mm256_andnot_ps(sign, v[0]);
    for (int i = 1; i < 32; i++) mx = _mm256_max_ps(mx, _mm256_andnot_ps(sign, v[i]));
    __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(mx), _mm256_extractf128_ps(mx, 1));
    m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
    m4 = _mm_max_ss(m4, _mm_movehdup_ps(m4));
    const float amax = _mm_cvtss_f32(m4);
    if (amax == 0.0f) { memset(y, 0, sizeof(*y)); return; }
    y->d = amax / 127.0f;
    const __m256 id = _mm256_set1_ps(127.0f / amax);
    const __m256i ones = _mm256_set1_epi16(1);
    for (int g = 0; g < 8; g++) {
        /* 32 values -> 32 int8, in order */
        const __m256i a = _mm256_cvtps_epi32(_mm256_mul_ps(v[4 * g + 0], id));
        const __m256i b = _mm256_cvtps_epi32(_mm256_mul_ps(v[4 * g + 1], id));
        const __m256i c = _mm256_cvtps_epi32(_mm256_mul_ps(v[4 * g + 2], id));
        const __m256i d = _mm256_cvtps_epi32(_mm256_mul_ps(v[4 * g + 3], id));
        const __m256i ab = _mm256_packs_epi32(a, b), cd = _mm256_packs_epi32(c, d);
        const __m256i s16 = _mm256_add_epi16(ab, cd);
        __m256i q = _mm256_packs_epi16(ab, cd);
        q = _mm256_permutevar8x32_epi32(q, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
        q = _mm256_max_epi8(q, _mm256_set1_epi8(-127));
        _mm256_storeu_si256((__m256i *)(y->qs + 32 * g), q);
        const __m256i s32 = _mm256_madd_epi16(s16, ones);
        __m128i t = _mm_add_epi32(_mm256_castsi256_si128(s32), _mm256_extracti128_si256(s32, 1));
        t = _mm_add_epi32(t, _mm_shuffle_epi32(t, 0x4E));
        t = _mm_add_epi32(t, _mm_shuffle_epi32(t, 0xB1));
        y->bsums[g] = (int16_t)_mm_cvtsi128_si32(t);
    }
}

void q8k_quantize_avx(const float *x, q8k_block *y, uint64_t n) {
    for (uint64_t b = 0; b < n / 256; b++, x += 256, y++) {
        __m256 v[32];
        for (int i = 0; i < 32; i++) v[i] = _mm256_loadu_ps(x + 8 * i);
        q8k_block_avx(v, y);
    }
}

void q4e_silu_mul_quantize(const float *g, const float *u, q8k_block *y, uint64_t n) {
    const __m256 one = _mm256_set1_ps(1.0f), sign = _mm256_set1_ps(-0.0f);
    for (uint64_t b = 0; b < n / 256; b++, g += 256, u += 256, y++) {
        __m256 v[32];
        for (int i = 0; i < 32; i++) {
            const __m256 gv = _mm256_loadu_ps(g + 8 * i);
            const __m256 sg = _mm256_div_ps(gv, _mm256_add_ps(one, exp_ps(_mm256_xor_ps(gv, sign))));
            v[i] = _mm256_mul_ps(sg, _mm256_loadu_ps(u + 8 * i));
        }
        q8k_block_avx(v, y);
    }
}
