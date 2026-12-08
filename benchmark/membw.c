// CPU memory bandwidth + int8 GEMV (expert-like) microbenchmark.
// gcc -O3 -march=native -fopenmp membw.c -o membw
#include <immintrin.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

static double read_bw(const uint8_t *buf, size_t n, int threads, int reps) {
    double best = 1e9; volatile long long sink = 0;
    for (int r = 0; r < reps; r++) {
        double t0 = now(); long long acc = 0;
#pragma omp parallel for num_threads(threads) reduction(+:acc) schedule(static)
        for (size_t i = 0; i < n; i += 256) {
            const __m256i *p = (const __m256i *)(buf + i);
            __m256i a = _mm256_xor_si256(_mm256_load_si256(p), _mm256_load_si256(p + 1));
            a = _mm256_xor_si256(a, _mm256_xor_si256(_mm256_load_si256(p + 2), _mm256_load_si256(p + 3)));
            a = _mm256_xor_si256(a, _mm256_xor_si256(_mm256_load_si256(p + 4), _mm256_load_si256(p + 5)));
            a = _mm256_xor_si256(a, _mm256_xor_si256(_mm256_load_si256(p + 6), _mm256_load_si256(p + 7)));
            acc += _mm256_extract_epi64(a, 0);
        }
        double dt = now() - t0; sink += acc; if (dt < best) best = dt;
    }
    return n / best / 1e9;
}

// Q4-ish expert GEMV: weights as packed int4 (2 per byte), activations int8, VNNI dot.
// rows x cols, per-32 block scale ignored (cost model only: unpack + dpbusd).
static double gemv_q4(const uint8_t *w, const int8_t *x, int32_t *y, int rows, int cols, int threads, int reps) {
    double best = 1e9;
    for (int r = 0; r < reps; r++) {
        double t0 = now();
#pragma omp parallel for num_threads(threads) schedule(static)
        for (int i = 0; i < rows; i++) {
            const uint8_t *wr = w + (size_t)i * cols / 2;
            __m256i acc = _mm256_setzero_si256();
            const __m256i m = _mm256_set1_epi8(0x0f);
            for (int j = 0; j < cols; j += 64) {
                __m256i q = _mm256_loadu_si256((const __m256i *)(wr + j / 2));
                __m256i lo = _mm256_and_si256(q, m);
                __m256i hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), m);
                __m256i xa = _mm256_loadu_si256((const __m256i *)(x + j));
                __m256i xb = _mm256_loadu_si256((const __m256i *)(x + j + 32));
                acc = _mm256_dpbusd_avx_epi32(acc, lo, xa);
                acc = _mm256_dpbusd_avx_epi32(acc, hi, xb);
            }
            __m128i s = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
            s = _mm_hadd_epi32(s, s); s = _mm_hadd_epi32(s, s);
            y[i] = _mm_cvtsi128_si32(s);
        }
        double dt = now() - t0; if (dt < best) best = dt;
    }
    return best;
}

int main(void) {
    size_t n = (size_t)4 << 30; // 4 GiB
    uint8_t *buf = aligned_alloc(64, n);
    memset(buf, 1, n);
    printf("== CPU read bandwidth (4 GiB buffer, AVX2) ==\n");
    int ts[] = {1, 2, 4, 6, 8, 12, 16, 22};
    for (int k = 0; k < 8; k++) printf("threads=%2d  %6.1f GB/s\n", ts[k], read_bw(buf, n, ts[k], 4));

    // Expert shapes for Qwen4-35B: gate/up 2048->512, down 512->2048; 8 experts per layer.
    // Model one layer: 8 experts x (gate+up: 1024 rows x 2048) + (down: 2048 rows x 512)
    // Weights spread across a big buffer to defeat cache (simulate random expert choice).
    printf("== Q4 expert GEMV per layer (8 experts, VNNI, weights cold in DRAM) ==\n");
    int8_t *x = aligned_alloc(64, 4096); memset(x, 3, 4096);
    int32_t *y = aligned_alloc(64, 4096 * 4);
    size_t per_expert = (size_t)1024 * 2048 / 2 + (size_t)2048 * 512 / 2; // bytes
    int tt[] = {4, 6, 8, 12, 16};
    for (int k = 0; k < 5; k++) {
        double tot = 0; int layers = 40;
        for (int L = 0; L < layers; L++) {
            for (int e = 0; e < 8; e++) {
                size_t off = ((size_t)(L * 8 + e) * 7919 % 2000) * per_expert; // ~2 GB spread
                const uint8_t *we = buf + off;
                tot += gemv_q4(we, x, y, 1024, 2048, tt[k], 1);
                tot += gemv_q4(we + (size_t)1024 * 2048 / 2, x, y, 2048, 512, tt[k], 1);
            }
        }
        double bytes = (double)per_expert * 8 * layers;
        printf("threads=%2d  40 layers: %6.2f ms  (%5.1f GB/s effective, %.0f MB)\n", tt[k], tot * 1e3, bytes / tot / 1e9, bytes / 1e6);
    }
    return 0;
}
