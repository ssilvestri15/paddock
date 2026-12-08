#ifndef Q4E_CPU_KERNELS_H
#define Q4E_CPU_KERNELS_H

#include <stdint.h>

/* Activation block for quantized dot products: 256 int8 values with one scale,
 * plus the sum of each 32-value group (for the Q4_K/Q5_K min terms). */
typedef struct {
    float d;
    int16_t bsums[8];
    int8_t qs[256];
} q8k_block;

/* n must be a multiple of 256. */
void q8k_quantize(const float *x, q8k_block *y, uint64_t n);
/* AVX2 versions: same rounding (to nearest even) as q8k_quantize. */
void q8k_quantize_avx(const float *x, q8k_block *y, uint64_t n);
/* y = q8k(silu(g) * u), with a polynomial exp. */
void q4e_silu_mul_quantize(const float *g, const float *u, q8k_block *y, uint64_t n);
void q8k_dequantize(const q8k_block *x, float *y, uint64_t n);

/* Dot of one weight row (`nb` super-blocks of 256) with a quantized activation. */
typedef float (*q4e_dot_fn)(const uint8_t *row, const q8k_block *x, uint64_t nb);

/* Returns the fastest dot for a ggml type (AVX-VNNI when compiled in), or NULL. */
q4e_dot_fn q4e_dot_for(uint32_t type);
/* Two rows `stride` bytes apart against the same activation: out[0], out[1]. */
typedef void (*q4e_dot2_fn)(const uint8_t *row, uint64_t stride, const q8k_block *x, uint64_t nb, float *out);
q4e_dot2_fn q4e_dot2_for(uint32_t type);

/* Activation layout the SIMD dot of a type expects: 0 = plain q8k, 1 = IQ4 pair-interleaved.
 * Quantize with q8k_quantize, then q4e_prepare_x(layout, ...) once before the SIMD dots.
 * The scalar dots always take the plain layout. */
int q4e_x_layout(uint32_t type);
void q4e_prepare_x(int layout, q8k_block *x, uint64_t nb);
/* Portable scalar versions, used to test the SIMD kernels. */
q4e_dot_fn q4e_dot_scalar_for(uint32_t type);

#endif
