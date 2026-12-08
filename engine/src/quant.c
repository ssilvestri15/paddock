/* Reference dequantizers for the ggml block formats in the Qwen4 GGUFs.
 * Block layouts and decode rules follow ggml (MIT License, ggml-quants.c). */
#include "quant.h"
#include "gguf.h"
#include "util.h"

static const int8_t kvalues_iq4nl[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };

static inline void scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

static void deq_q8_0(const uint8_t *p, float *y, uint64_t n) {
    for (uint64_t b = 0; b < n / 32; b++, p += 34) {
        const float d = q4e_f16_to_f32(q4e_rd16(p));
        const int8_t *qs = (const int8_t *)(p + 2);
        for (int j = 0; j < 32; j++) y[b * 32 + j] = d * (float)qs[j];
    }
}

static void deq_q4_0(const uint8_t *p, float *y, uint64_t n) {
    for (uint64_t b = 0; b < n / 32; b++, p += 18) {
        const float d = q4e_f16_to_f32(q4e_rd16(p));
        for (int j = 0; j < 16; j++) {
            y[b * 32 + j] = d * ((float)(p[2 + j] & 0xF) - 8.0f);
            y[b * 32 + 16 + j] = d * ((float)(p[2 + j] >> 4) - 8.0f);
        }
    }
}

static void deq_iq4_nl(const uint8_t *p, float *y, uint64_t n) {
    for (uint64_t b = 0; b < n / 32; b++, p += 18) {
        const float d = q4e_f16_to_f32(q4e_rd16(p));
        const uint8_t *qs = p + 2;
        for (int j = 0; j < 16; j++) {
            y[b * 32 + j] = d * (float)kvalues_iq4nl[qs[j] & 0xF];
            y[b * 32 + 16 + j] = d * (float)kvalues_iq4nl[qs[j] >> 4];
        }
    }
}

/* block_q4_K: d, dmin (f16), scales[12], qs[128] = 144 bytes */
static void deq_q4_k(const uint8_t *p, float *y, uint64_t n) {
    for (uint64_t b = 0; b < n / 256; b++, p += 144) {
        const float d = q4e_f16_to_f32(q4e_rd16(p)), dmin = q4e_f16_to_f32(q4e_rd16(p + 2));
        const uint8_t *sc = p + 4, *q = p + 16;
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t s, m;
            scale_min_k4(is + 0, sc, &s, &m);
            const float d1 = d * s, m1 = dmin * m;
            scale_min_k4(is + 1, sc, &s, &m);
            const float d2 = d * s, m2 = dmin * m;
            for (int l = 0; l < 32; l++) *y++ = d1 * (float)(q[l] & 0xF) - m1;
            for (int l = 0; l < 32; l++) *y++ = d2 * (float)(q[l] >> 4) - m2;
            q += 32;
            is += 2;
        }
    }
}

/* block_q5_K: d, dmin (f16), scales[12], qh[32], qs[128] = 176 bytes */
static void deq_q5_k(const uint8_t *p, float *y, uint64_t n) {
    for (uint64_t b = 0; b < n / 256; b++, p += 176) {
        const float d = q4e_f16_to_f32(q4e_rd16(p)), dmin = q4e_f16_to_f32(q4e_rd16(p + 2));
        const uint8_t *sc = p + 4, *qh = p + 16, *ql = p + 48;
        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < 256; j += 64) {
            uint8_t s, m;
            scale_min_k4(is + 0, sc, &s, &m);
            const float d1 = d * s, m1 = dmin * m;
            scale_min_k4(is + 1, sc, &s, &m);
            const float d2 = d * s, m2 = dmin * m;
            for (int l = 0; l < 32; l++) *y++ = d1 * (float)((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - m1;
            for (int l = 0; l < 32; l++) *y++ = d2 * (float)((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - m2;
            ql += 32;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
}

/* block_q6_K: ql[128], qh[64], scales[16] (int8), d (f16) = 210 bytes */
static void deq_q6_k(const uint8_t *p, float *y, uint64_t n) {
    for (uint64_t b = 0; b < n / 256; b++, p += 210) {
        const float d = q4e_f16_to_f32(q4e_rd16(p + 208));
        const uint8_t *ql = p, *qh = p + 128;
        const int8_t *sc = (const int8_t *)(p + 192);
        for (int h = 0; h < 256; h += 128) {
            for (int l = 0; l < 32; l++) {
                const int is = l / 16;
                const int q1 = (int)((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int q2 = (int)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int q3 = (int)((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int q4 = (int)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                y[l + 0] = d * sc[is + 0] * q1;
                y[l + 32] = d * sc[is + 2] * q2;
                y[l + 64] = d * sc[is + 4] * q3;
                y[l + 96] = d * sc[is + 6] * q4;
            }
            y += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
}

/* block_iq4_xs: d (f16), scales_h (u16), scales_l[4], qs[128] = 136 bytes */
static void deq_iq4_xs(const uint8_t *p, float *y, uint64_t n) {
    for (uint64_t b = 0; b < n / 256; b++, p += 136) {
        const float d = q4e_f16_to_f32(q4e_rd16(p));
        const uint16_t sh = q4e_rd16(p + 2);
        const uint8_t *sl = p + 4, *qs = p + 8;
        for (int ib = 0; ib < 8; ib++) {
            const int ls = ((sl[ib / 2] >> 4 * (ib % 2)) & 0xF) | (((sh >> 2 * ib) & 3) << 4);
            const float dl = d * (float)(ls - 32);
            for (int j = 0; j < 16; j++) {
                y[j] = dl * (float)kvalues_iq4nl[qs[j] & 0xF];
                y[j + 16] = dl * (float)kvalues_iq4nl[qs[j] >> 4];
            }
            y += 32;
            qs += 16;
        }
    }
}

void q4e_dequant_row(uint32_t type, const uint8_t *src, float *dst, uint64_t n) {
    switch (type) {
    case GG_F32: memcpy(dst, src, (size_t)n * 4); break;
    case GG_F16: for (uint64_t i = 0; i < n; i++) dst[i] = q4e_f16_to_f32(q4e_rd16(src + 2 * i)); break;
    case GG_BF16: for (uint64_t i = 0; i < n; i++) dst[i] = q4e_bf16_to_f32(q4e_rd16(src + 2 * i)); break;
    case GG_Q8_0: deq_q8_0(src, dst, n); break;
    case GG_Q4_0: deq_q4_0(src, dst, n); break;
    case GG_IQ4_NL: deq_iq4_nl(src, dst, n); break;
    case GG_Q4_K: deq_q4_k(src, dst, n); break;
    case GG_Q5_K: deq_q5_k(src, dst, n); break;
    case GG_Q6_K: deq_q6_k(src, dst, n); break;
    case GG_IQ4_XS: deq_iq4_xs(src, dst, n); break;
    default: fprintf(stderr, "q4e: cannot dequantize type %s (%u)\n", gg_type_name(type), type); exit(1);
    }
}
