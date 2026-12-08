#include <stdio.h>
#include <stdlib.h>
/* Qwen4-35B-A3B ("qwen4exp") GGUF binding. Tensor names and the fused-tensor
 * splits follow llama.cpp's converter, as bound by ds4 (MIT). */
#include "model.h"
#include "util.h"
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

static q4e_mat mat_of(const gg_tensor *t) {
    q4e_mat w;
    w.data = t->data;
    w.type = t->type;
    w.ncols = t->dim[0];
    w.nrows = t->dim[1] * t->dim[2] * t->dim[3];
    w.row_bytes = gg_row_bytes(t->type, t->dim[0]);
    return w;
}

static q4e_mat need_mat(q4e_model *m, const char *fmt, uint32_t il) {
    char name[160];
    snprintf(name, sizeof(name), fmt, il);
    return mat_of(gg_need(&m->gg, name));
}

static q4e_mat rows_view(q4e_mat w, uint64_t r0, uint64_t n) {
    if (r0 + n > w.nrows) q4e_die("row view out of range");
    w.data += r0 * w.row_bytes;
    w.nrows = n;
    return w;
}

/* A fused tensor stored as [left rows | right rows]. */
static void split_rows(q4e_model *m, const char *fmt, uint32_t il, uint64_t left, q4e_mat *a, q4e_mat *b) {
    q4e_mat w = need_mat(m, fmt, il);
    *a = rows_view(w, 0, left);
    *b = rows_view(w, left, w.nrows - left);
}

static void require_f32(const q4e_mat *w, const char *what) {
    if (w->type != GG_F32) { fprintf(stderr, "q4e: %s must be F32 (is %s)\n", what, gg_type_name(w->type)); exit(1); }
}

void q4e_model_load(q4e_model *m, const char *path) {
    memset(m, 0, sizeof(*m));
    gg_open(&m->gg, path);
    {   /* Q4E_OVERRIDE: GGUF(s) with replacement tensors, separated by ';' (uncensored variants and the like) */
        /* read from the process environment, not the C runtime's copy: a host (the Python server) may change
         * it between two engine loads, for example to switch between the normal and the uncensored variant */
        char buf[2048];
        const char *ov = NULL;
#ifdef _WIN32
        const DWORD n = GetEnvironmentVariableA("Q4E_OVERRIDE", buf, sizeof buf);
        if (n > 0 && n < sizeof buf) ov = buf;
#else
        ov = getenv("Q4E_OVERRIDE");
        if (ov) { snprintf(buf, sizeof buf, "%s", ov); ov = buf; }
#endif
        if (ov && *ov) {
            for (char *t = strtok(buf, ";"); t; t = strtok(NULL, ";")) {
                const int n = gg_overlay(&m->gg, t);
                fprintf(stderr, "q4e: %d tensors replaced from %s\n", n, t);
            }
        }
    }
    const gg_file *g = &m->gg;
    q4e_config *c = &m->c;
    const gg_kv *arch = gg_find_kv(g, "general.architecture");
    if (!arch || arch->type != GV_STR) q4e_die("missing general.architecture");
    uint64_t alen; memcpy(&alen, arch->val, 8);
    if (alen != 8 || memcmp(arch->val + 8, "qwen4exp", 8) != 0) q4e_die("not a qwen4exp GGUF");
#define K(s) "qwen4exp." s
    c->n_layer = (uint32_t)gg_kv_uint(g, K("block_count"));
    c->n_nextn = (uint32_t)gg_kv_uint_or(g, K("nextn_predict_layers"), 0);
    c->n_trunk = c->n_layer - c->n_nextn;
    c->n_embd = (uint32_t)gg_kv_uint(g, K("embedding_length"));
    c->n_head = (uint32_t)gg_kv_uint(g, K("attention.head_count"));
    c->n_head_kv = (uint32_t)gg_kv_uint(g, K("attention.head_count_kv"));
    c->head_dim = (uint32_t)gg_kv_uint(g, K("attention.key_length"));
    c->n_rot = (uint32_t)gg_kv_uint(g, K("rope.dimension_count"));
    c->n_expert = (uint32_t)gg_kv_uint(g, K("expert_count"));
    c->n_expert_used = (uint32_t)gg_kv_uint(g, K("expert_used_count"));
    c->n_ff_exp = (uint32_t)gg_kv_uint(g, K("expert_feed_forward_length"));
    c->n_ff_shexp = (uint32_t)gg_kv_uint(g, K("expert_shared_feed_forward_length"));
    c->n_hc = (uint32_t)gg_kv_uint(g, K("hyper_connection.count"));
    c->hc_rank = (uint32_t)gg_kv_uint(g, K("hyper_connection.low_rank"));
    c->lin_k_heads = (uint32_t)gg_kv_uint(g, K("ssm.group_count"));
    c->lin_v_heads = (uint32_t)gg_kv_uint(g, K("ssm.time_step_rank"));
    c->lin_head_dim = (uint32_t)gg_kv_uint(g, K("ssm.state_size"));
    c->lin_conv = (uint32_t)gg_kv_uint(g, K("ssm.conv_kernel"));
    c->idx_heads = (uint32_t)gg_kv_uint(g, K("attention.indexer.head_count"));
    c->idx_head_dim = (uint32_t)gg_kv_uint(g, K("attention.indexer.key_length"));
    c->idx_top_k = (uint32_t)gg_kv_uint(g, K("attention.indexer.top_k"));
    c->full_attn_interval = (uint32_t)gg_kv_uint(g, K("full_attention_interval"));
    c->idx_ratio = (uint32_t)gg_kv_arr_int(g, K("attention.compress_ratios"), c->full_attn_interval - 1u);
    c->ple_layer = (uint32_t)gg_kv_arr_int(g, K("ple.layers"), 0);
    c->ple_ngram = (uint32_t)gg_kv_uint(g, K("ple.ngram_size"));
    c->ple_heads_per_ngram = (uint32_t)gg_kv_uint(g, K("ple.heads_per_ngram"));
    c->ple_conv = (uint32_t)gg_kv_uint(g, K("ple.conv_kernel"));
    c->ple_eos_id = (int32_t)gg_kv_uint(g, K("ple.eos_token_id"));
    c->ple_head_dim = (uint32_t)gg_kv_uint(g, K("embedding_length_per_layer_input"));
    c->ple_heads = (c->ple_ngram - 1u) * c->ple_heads_per_ngram;
    if (c->ple_heads > Q4E_MAX_PLE_HEADS || c->ple_ngram > 4) q4e_die("unexpected n-gram layout");
    if (c->ple_heads * c->ple_head_dim != c->n_embd) q4e_die("n-gram heads do not tile the embedding");
    for (uint32_t i = 0; i < c->ple_ngram; i++) c->ple_mult[i] = (uint64_t)gg_kv_arr_int(g, K("ple.layer_multipliers"), i);
    for (uint32_t h = 0; h < c->ple_heads; h++) {
        c->ple_head_offset[h] = (uint64_t)gg_kv_arr_int(g, K("ple.head_offsets"), h);
        c->ple_head_vocab[h] = (uint64_t)gg_kv_arr_int(g, K("ple.head_vocab_sizes"), h);
    }
    c->rms_eps = (float)gg_kv_float(g, K("attention.layer_norm_rms_epsilon"));
    c->rope_base = gg_kv_float(g, K("rope.freq_base"));
#undef K
    if (c->n_layer > Q4E_MAX_LAYERS || c->n_rot > 128) q4e_die("model larger than compiled limits");
    for (uint32_t i = 0; i < c->n_rot / 2u; i++)
        c->rope_freq[i] = (float)pow(c->rope_base, -2.0 * (double)i / (double)c->n_rot);

    m->token_embd = mat_of(gg_need(g, "token_embd.weight"));
    m->output = mat_of(gg_need(g, "output.weight"));
    m->output_hc_norm = mat_of(gg_need(g, "output_hc_norm.weight"));
    m->output_hc_down = mat_of(gg_need(g, "output_hc_down.weight"));
    m->output_hc_up = mat_of(gg_need(g, "output_hc_up.weight"));
    m->ngram = mat_of(gg_need(g, "per_layer_token_embd.weight"));
    c->n_vocab = (uint32_t)m->token_embd.nrows;
    require_f32(&m->output_hc_norm, "output_hc_norm");

    const uint64_t conv_dim = (uint64_t)(2u * c->lin_k_heads + c->lin_v_heads) * c->lin_head_dim;
    for (uint32_t il = 0; il < c->n_layer; il++) {   /* trunk, then the MTP layer(s): attention layers */
        q4e_layer *l = &m->layer[il];
        l->hc_attn_norm = need_mat(m, "blk.%u.hc_attn_norm.weight", il);
        split_rows(m, "blk.%u.hc_attn_down_inject.weight", il, c->hc_rank, &l->hc_attn_down, &l->hc_attn_inject);
        l->hc_attn_up = need_mat(m, "blk.%u.hc_attn_up.weight", il);
        l->hc_ffn_norm = need_mat(m, "blk.%u.hc_ffn_norm.weight", il);
        split_rows(m, "blk.%u.hc_ffn_down_inject.weight", il, c->hc_rank, &l->hc_ffn_down, &l->hc_ffn_inject);
        l->hc_ffn_up = need_mat(m, "blk.%u.hc_ffn_up.weight", il);
        require_f32(&l->hc_attn_norm, "hc_attn_norm");
        require_f32(&l->hc_ffn_norm, "hc_ffn_norm");
        if (q4e_layer_is_linear(c, il)) {
            split_rows(m, "blk.%u.attn_qkv_gate.weight", il, conv_dim, &l->lin_qkv, &l->lin_gate);
            l->lin_conv = need_mat(m, "blk.%u.ssm_conv1d.weight", il);
            l->lin_dt_bias = need_mat(m, "blk.%u.ssm_dt.bias", il);
            l->lin_a = need_mat(m, "blk.%u.ssm_a", il);
            split_rows(m, "blk.%u.ssm_beta_alpha.weight", il, c->lin_v_heads, &l->lin_beta, &l->lin_alpha);
            l->lin_norm = need_mat(m, "blk.%u.ssm_norm.weight", il);
            l->lin_out = need_mat(m, "blk.%u.ssm_out.weight", il);
            require_f32(&l->lin_conv, "ssm_conv1d");
            require_f32(&l->lin_dt_bias, "ssm_dt.bias");
            require_f32(&l->lin_a, "ssm_a");
            require_f32(&l->lin_norm, "ssm_norm");
        } else {
            l->attn_q = need_mat(m, "blk.%u.attn_q.weight", il);
            l->attn_k = need_mat(m, "blk.%u.attn_k.weight", il);
            l->attn_v = need_mat(m, "blk.%u.attn_v.weight", il);
            l->attn_out = need_mat(m, "blk.%u.attn_output.weight", il);
            l->attn_q_norm = need_mat(m, "blk.%u.attn_q_norm.weight", il);
            l->attn_k_norm = need_mat(m, "blk.%u.attn_k_norm.weight", il);
            l->idx_q = need_mat(m, "blk.%u.indexer.q_proj.weight", il);
            l->idx_k = need_mat(m, "blk.%u.indexer.k_proj.weight", il);
            l->idx_q_norm = need_mat(m, "blk.%u.indexer.q_norm.weight", il);
            l->idx_k_norm = need_mat(m, "blk.%u.indexer.k_norm.weight", il);
            require_f32(&l->attn_q_norm, "attn_q_norm");
            require_f32(&l->attn_k_norm, "attn_k_norm");
            require_f32(&l->idx_q_norm, "indexer.q_norm");
            require_f32(&l->idx_k_norm, "indexer.k_norm");
        }
        if (il == c->ple_layer) {
            l->ple_key = need_mat(m, "blk.%u.ple_key.weight", il);
            l->ple_value = need_mat(m, "blk.%u.ple_value.weight", il);
            l->ple_norm_key = need_mat(m, "blk.%u.ple_norm_key.weight", il);
            l->ple_norm_query = need_mat(m, "blk.%u.ple_norm_query.weight", il);
            l->ple_norm_conv = need_mat(m, "blk.%u.ple_norm_conv.weight", il);
            l->ple_conv = need_mat(m, "blk.%u.ple_conv1d.weight", il);
        }
        l->router = need_mat(m, "blk.%u.ffn_gate_inp.weight", il);
        l->gate_exps = need_mat(m, "blk.%u.ffn_gate_exps.weight", il);
        l->up_exps = need_mat(m, "blk.%u.ffn_up_exps.weight", il);
        l->down_exps = need_mat(m, "blk.%u.ffn_down_exps.weight", il);
        l->shexp_gate_inp = need_mat(m, "blk.%u.ffn_gate_inp_shexp.weight", il);
        l->shexp_gate = need_mat(m, "blk.%u.ffn_gate_shexp.weight", il);
        l->shexp_up = need_mat(m, "blk.%u.ffn_up_shexp.weight", il);
        l->shexp_down = need_mat(m, "blk.%u.ffn_down_shexp.weight", il);
        if (il >= c->n_trunk) {
            l->nextn_eh_proj = need_mat(m, "blk.%u.nextn.eh_proj.weight", il);
            l->nextn_enorm = need_mat(m, "blk.%u.nextn.enorm.weight", il);
            l->nextn_hnorm = need_mat(m, "blk.%u.nextn.hnorm.weight", il);
            l->nextn_head_norm = need_mat(m, "blk.%u.nextn.hc_head_norm.weight", il);
            l->nextn_head_down = need_mat(m, "blk.%u.nextn.hc_head_down.weight", il);
            l->nextn_head_up = need_mat(m, "blk.%u.nextn.hc_head_up.weight", il);
            require_f32(&l->nextn_enorm, "nextn.enorm");
            require_f32(&l->nextn_hnorm, "nextn.hnorm");
            require_f32(&l->nextn_head_norm, "nextn.hc_head_norm");
        }
    }
}

void q4e_model_free(q4e_model *m) { gg_close(&m->gg); }

void q4e_model_print(const q4e_model *m) {
    const q4e_config *c = &m->c;
    fprintf(stderr,
            "q4e: qwen4exp layers=%u (trunk %u + mtp %u) embd=%u hc=%u x rank %u vocab=%u\n"
            "     attn heads=%u kv=%u dim=%u rot=%u | gdn k=%u v=%u dim=%u conv=%u | idx heads=%u dim=%u top_k=%u ratio=%u\n"
            "     moe %u experts, %u used, ff=%u, shared ff=%u | ple layer=%u ngram=%u heads=%u dim=%u conv=%u eos=%d\n"
            "     tensors=%zu splits=%d rope_base=%.0f eps=%g\n",
            c->n_layer, c->n_trunk, c->n_nextn, c->n_embd, c->n_hc, c->hc_rank, c->n_vocab,
            c->n_head, c->n_head_kv, c->head_dim, c->n_rot, c->lin_k_heads, c->lin_v_heads, c->lin_head_dim, c->lin_conv,
            c->idx_heads, c->idx_head_dim, c->idx_top_k, c->idx_ratio,
            c->n_expert, c->n_expert_used, c->n_ff_exp, c->n_ff_shexp, c->ple_layer, c->ple_ngram, c->ple_heads,
            c->ple_head_dim, c->ple_conv, c->ple_eos_id, m->gg.nt, m->gg.nmaps, c->rope_base, c->rms_eps);
}
