#ifndef Q4E_QUANT_H
#define Q4E_QUANT_H

#include <stdint.h>

/* Dequantize one row of `n` elements starting at `src` (row-aligned) into `dst`.
 * Formats follow ggml's block layouts (MIT). */
void q4e_dequant_row(uint32_t type, const uint8_t *src, float *dst, uint64_t n);

#endif
