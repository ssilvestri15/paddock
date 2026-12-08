#ifndef Q4E_UTIL_H
#define Q4E_UTIL_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#ifdef _MSC_VER
#define Q4E_NORETURN __declspec(noreturn)
#else
#define Q4E_NORETURN __attribute__((noreturn))
#endif

Q4E_NORETURN static inline void q4e_die(const char *msg) {
    fprintf(stderr, "q4e: %s\n", msg);
    exit(1);
}

static inline void *q4e_malloc(size_t n) {
    void *p = malloc(n ? n : 1);
    if (!p) q4e_die("out of memory");
    return p;
}

static inline void *q4e_calloc(size_t n, size_t s) {
    void *p = calloc(n ? n : 1, s ? s : 1);
    if (!p) q4e_die("out of memory");
    return p;
}

static inline float q4e_f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu, man = h & 0x3ffu, bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else { /* subnormal: normalise */
            exp = 127 - 15 + 1;
            while (!(man & 0x400u)) { man <<= 1; exp--; }
            man &= 0x3ffu;
            bits = sign | (exp << 23) | (man << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (man << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (man << 13);
    }
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

static inline float q4e_bf16_to_f32(uint16_t h) {
    const uint32_t bits = (uint32_t)h << 16;
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

static inline uint16_t q4e_rd16(const uint8_t *p) { uint16_t v; memcpy(&v, p, 2); return v; }

static inline float q4e_sigmoid(float x) {
    if (x >= 0.0f) { const float e = expf(-x); return 1.0f / (1.0f + e); }
    const float e = expf(x);
    return e / (1.0f + e);
}

static inline float q4e_silu(float x) { return x * q4e_sigmoid(x); }

static inline float q4e_softplus(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

#endif
