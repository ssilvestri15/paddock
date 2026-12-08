#ifndef Q4E_REF_H
#define Q4E_REF_H

#include "model.h"

/* Slow, exact CPU reference forward for one token at a time (text only).
 * Ported from ds4's qwen4_ref_* (MIT); used as the correctness oracle. */
typedef struct {
    uint32_t cap;
    float *lin_state;  /* [layer][Hv][D][D] */
    float *lin_hist;   /* [layer][K-1][conv_dim], oldest first */
    float *ple_hist;   /* [(Kp-1)*ngram][hc_dim], oldest first */
    int32_t ple_prev[4];
    float *attn_k, *attn_v; /* [layer][cap][Hkv*D] */
    float *idx_k;      /* [layer][cap][Di] */
} q4e_ref_state;

void q4e_ref_init(q4e_ref_state *st, const q4e_model *m, uint32_t cap);
void q4e_ref_free(q4e_ref_state *st);

/* Runs `token` at position `pos` (positions must be fed in order from 0).
 * Writes n_vocab logits when `logits` is non-NULL. */
void q4e_ref_forward(const q4e_model *m, q4e_ref_state *st, int32_t token, uint32_t pos, float *logits);

/* Optional observer: called with the residual streams after each half layer
 * (step 2*il after attention, 2*il+1 after the MoE). */
extern void (*q4e_ref_hook)(uint32_t step, const float *R, void *ctx);
extern void *q4e_ref_hook_ctx;

/* The 16 n-gram table rows for `token`; advances the newest-first history. */
void q4e_ple_rows(const q4e_config *c, int32_t token, int32_t *prev, uint64_t *rows);

#endif
