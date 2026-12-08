#ifndef Q4E_MODEL_H
#define Q4E_MODEL_H

#include <stdbool.h>
#include <stdint.h>
#include "gguf.h"

#define Q4E_MAX_LAYERS 48
#define Q4E_MAX_PLE_HEADS 32

/* A row-major weight view: `nrows` rows of `ncols` elements, each `row_bytes` long. */
typedef struct {
    const uint8_t *data;
    uint32_t type;
    uint64_t ncols, nrows;
    uint64_t row_bytes;
} q4e_mat;

typedef struct {
    uint32_t n_layer;        /* including MTP (nextn) layers */
    uint32_t n_trunk;        /* n_layer - n_nextn */
    uint32_t n_nextn;
    uint32_t n_embd;         /* 2048 */
    uint32_t n_vocab;
    uint32_t n_head, n_head_kv, head_dim, n_rot;
    uint32_t n_expert, n_expert_used, n_ff_exp, n_ff_shexp;
    uint32_t n_hc, hc_rank;
    uint32_t lin_k_heads, lin_v_heads, lin_head_dim, lin_conv;
    uint32_t idx_heads, idx_head_dim, idx_top_k, idx_ratio;
    uint32_t full_attn_interval;
    uint32_t ple_layer, ple_ngram, ple_heads_per_ngram, ple_conv, ple_head_dim, ple_heads;
    int32_t ple_eos_id;
    uint64_t ple_mult[4];
    uint64_t ple_head_offset[Q4E_MAX_PLE_HEADS];
    uint64_t ple_head_vocab[Q4E_MAX_PLE_HEADS];
    float rms_eps;
    double rope_base;
    float rope_freq[64];
} q4e_config;

typedef struct {
    q4e_mat hc_attn_norm, hc_attn_down, hc_attn_inject, hc_attn_up;
    q4e_mat hc_ffn_norm, hc_ffn_down, hc_ffn_inject, hc_ffn_up;
    /* Gated DeltaNet */
    q4e_mat lin_qkv, lin_gate, lin_beta, lin_alpha, lin_conv, lin_dt_bias, lin_a, lin_norm, lin_out;
    /* QSA attention */
    q4e_mat attn_q, attn_k, attn_v, attn_out, attn_q_norm, attn_k_norm;
    q4e_mat idx_q, idx_k, idx_q_norm, idx_k_norm;
    /* n-gram embedding injection */
    q4e_mat ple_key, ple_value, ple_norm_key, ple_norm_query, ple_norm_conv, ple_conv;
    /* MoE */
    q4e_mat router, gate_exps, up_exps, down_exps;
    q4e_mat shexp_gate_inp, shexp_gate, shexp_up, shexp_down;
    /* MTP (nextn) layer only */
    q4e_mat nextn_eh_proj, nextn_enorm, nextn_hnorm, nextn_head_norm, nextn_head_down, nextn_head_up;
} q4e_layer;

typedef struct {
    gg_file gg;
    q4e_config c;
    q4e_layer layer[Q4E_MAX_LAYERS];
    q4e_mat token_embd, output, output_hc_norm, output_hc_down, output_hc_up;
    q4e_mat ngram;           /* per_layer_token_embd: rows of ple_head_dim */
} q4e_model;

void q4e_model_load(q4e_model *m, const char *path);
void q4e_model_free(q4e_model *m);
void q4e_model_print(const q4e_model *m);

static inline bool q4e_layer_is_linear(const q4e_config *c, uint32_t il) {
    return il < c->n_trunk && (il + 1u) % c->full_attn_interval != 0u;
}

static inline const float *q4e_f32(const q4e_mat *w) {
    return (const float *)w->data;
}

#endif
