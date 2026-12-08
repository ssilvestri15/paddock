#ifndef Q4E_CPU_MOE_H
#define Q4E_CPU_MOE_H

#include "model.h"
#include "threads.h"

/* Routed-expert weights of one layer. Expert e owns rows [e*F, (e+1)*F) of gate/up
 * and rows [e*E, (e+1)*E) of down. */
typedef struct {
    q4e_mat gate, up, down;
} q4e_moe_w;

#define Q4E_MOE_MAX_K 16
#define Q4E_MOE_MAX_ITEMS 128   /* (token, expert) pairs per multi call */

/* Scratch for one MoE call (sized for E=2048, F=512, K<=16). */
typedef struct q4e_moe_scratch q4e_moe_scratch;
q4e_moe_scratch *q4e_moe_scratch_new(uint32_t E, uint32_t F);
void q4e_moe_scratch_free(q4e_moe_scratch *s);

/* out[d] = sum_i w[i] * down_{ids[i]}( silu(gate_{ids[i]} x) * up_{ids[i]} x ), on the pool. */
void q4e_moe_routed(q4e_pool *pool, q4e_moe_scratch *s, const q4e_moe_w *w,
                    const float *x, const int32_t *ids, const float *wgt, int K, float *out);

/* nt <= 8 tokens in one pool run: token t has x[t], K_t[t] experts ids_t[t], weights wgt_t[t], output out[t]
 * (zeroed when K_t[t] == 0). */
void q4e_moe_routed_multi(q4e_pool *pool, q4e_moe_scratch *s, const q4e_moe_w *w, int nt,
                          const float *const *x, const int32_t *const *ids_t, const float *const *wgt_t, const int *K_t, float *const *out);

#endif
