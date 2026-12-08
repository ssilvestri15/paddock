#ifndef Q4E_NGRAM_H
#define Q4E_NGRAM_H

#include "model.h"

/* N-gram embedding rows (per_layer_token_embd) read straight from the SSD: unbuffered,
 * overlapped reads issued together, plus a direct-mapped RAM cache of raw rows. */
typedef struct q4e_ngram q4e_ngram;

typedef struct {
    uint64_t lookups, hits, reads;
    double read_s;          /* wall time spent waiting for reads */
} q4e_ngram_stats;

/* cache_rows: slots in the RAM cache (0 = none). mmap_only: read through the mapping instead. */
q4e_ngram *q4e_ngram_new(const q4e_model *m, uint64_t cache_rows, int mmap_only);
void q4e_ngram_free(q4e_ngram *n);
/* Dequantized embedding (ple_heads * ple_head_dim floats) for the given table rows. */
void q4e_ngram_fetch(q4e_ngram *n, const uint64_t *rows, float *emb);
void q4e_ngram_stats_get(const q4e_ngram *n, q4e_ngram_stats *s);
/* 0: through the mapping, 1: overlapped ReadFile, 2: IoRing */
int q4e_ngram_backend(const q4e_ngram *n);

#endif
