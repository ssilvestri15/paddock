// One persistent parallel region over all 40 layers; per layer, rows of 8 experts split across threads,
// spin barrier between gate/up and down. Models a tuned CPU MoE path.
// gcc -O3 -march=native -fopenmp expert2.c -o expert2
#include <immintrin.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static inline int32_t dotq4(const uint8_t *w, const int8_t *x, int cols) {
    __m256i acc = _mm256_setzero_si256(); const __m256i m = _mm256_set1_epi8(0x0f);
    for (int j = 0; j < cols; j += 64) {
        __m256i q = _mm256_loadu_si256((const __m256i *)(w + j / 2));
        acc = _mm256_dpbusd_avx_epi32(acc, _mm256_and_si256(q, m), _mm256_loadu_si256((const __m256i *)(x + j)));
        acc = _mm256_dpbusd_avx_epi32(acc, _mm256_and_si256(_mm256_srli_epi16(q, 4), m), _mm256_loadu_si256((const __m256i *)(x + j + 32)));
    }
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
    s = _mm_hadd_epi32(s, s); s = _mm_hadd_epi32(s, s); return _mm_cvtsi128_si32(s);
}
static inline void dot4(const uint8_t *w, size_t stride, const int8_t *x, int cols, int32_t *o) {
    __m256i a0=_mm256_setzero_si256(),a1=a0,a2=a0,a3=a0; const __m256i m=_mm256_set1_epi8(0x0f);
    for (int j=0;j<cols;j+=64){ __m256i xa=_mm256_loadu_si256((const __m256i*)(x+j)), xb=_mm256_loadu_si256((const __m256i*)(x+j+32));
#define R(A,K) { __m256i q=_mm256_loadu_si256((const __m256i*)(w+K*stride+j/2)); A=_mm256_dpbusd_avx_epi32(A,_mm256_and_si256(q,m),xa); A=_mm256_dpbusd_avx_epi32(A,_mm256_and_si256(_mm256_srli_epi16(q,4),m),xb);}
      R(a0,0) R(a1,1) R(a2,2) R(a3,3) }
    __m256i t[4]={a0,a1,a2,a3}; for(int k=0;k<4;k++){ __m128i s=_mm_add_epi32(_mm256_castsi256_si128(t[k]),_mm256_extracti128_si256(t[k],1)); s=_mm_hadd_epi32(s,s); s=_mm_hadd_epi32(s,s); o[k]=_mm_cvtsi128_si32(s);} }
int main(void) {
    const int L = 40, E = 8, H = 2048, F = 512;
    const size_t gu = (size_t)2 * F * H / 2, dn = (size_t)H * F / 2, per = gu + dn; // bytes per expert (4-bit)
    const size_t nexp = 256 * 40; size_t n = per * nexp;                            // ~10.7 GB: full expert set? too big for WSL 16G
    n = (size_t)6 << 30; size_t slots = n / per;
    uint8_t *buf = aligned_alloc(64, n); memset(buf, 0x35, n);
    int8_t *x = aligned_alloc(64, 4096); memset(x, 3, 4096);
    int32_t *y = aligned_alloc(64, (size_t)E * 2 * F * 4); int8_t *h = aligned_alloc(64, (size_t)E * F); memset(h, 1, E * F);
    int32_t *out = aligned_alloc(64, (size_t)E * H * 4);
    size_t sel[40][8]; unsigned s = 12345;
    int ts[] = {4, 6, 8, 10, 12, 16};
    for (int k = 0; k < 6; k++) {
        int T = ts[k]; double best = 1e9;
        for (int rep = 0; rep < 6; rep++) {
            for (int l = 0; l < L; l++) for (int e = 0; e < E; e++) { s = s * 1103515245u + 12345u; sel[l][e] = (s >> 8) % slots; }
            double t0 = now();
#pragma omp parallel num_threads(T)
            {
                int tid = omp_get_thread_num();
                for (int l = 0; l < L; l++) {
                    int rows = E * 2 * F; // gate+up rows across 8 experts
                    { int q=rows/4, b=q*tid/T*4, en=q*(tid+1)/T*4; for (int r=b;r<en;r+=4){ int e=r/(2*F), i=r%(2*F); dot4(buf+sel[l][e]*per+(size_t)i*H/2, H/2, x, H, y+r);} }
#pragma omp barrier
                    rows = E * H; // down rows
                    { int q=rows/4, b=q*tid/T*4, en=q*(tid+1)/T*4; for (int r=b;r<en;r+=4){ int e=r/H, i=r%H; dot4(buf+sel[l][e]*per+gu+(size_t)i*F/2, F/2, h+e*F, F, out+r);} }
#pragma omp barrier
                }
            }
            double dt = now() - t0; if (dt < best) best = dt;
        }
        double bytes = (double)per * E * L;
        printf("threads=%2d  40 layers x 8 experts: %6.2f ms  (%5.1f GB/s, %.0f MB)\n", T, best * 1e3, bytes / best / 1e9, bytes / 1e6);
    }
    return 0;
}
