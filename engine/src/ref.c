/* CPU reference forward for Qwen4-35B-A3B, ported from ds4's qwen4_ref_* (MIT License,
 * Copyright (c) 2026 The ds4.c authors). Math is kept identical: double accumulation,
 * same normalisation order, same tie rules. Only threading and data access differ. */
#include "ref.h"
#include "quant.h"
#include "util.h"
#include <float.h>

#define MAX_COLS 8192

/* out[r] = dot(w.row(r0 + r), x) for r < n. Rows are dequantized to float first. */
static void mv_rows(const q4e_mat *w, uint64_t r0, uint64_t n, const float *x, float *out) {
    if (w->ncols > MAX_COLS) q4e_die("matrix wider than MAX_COLS");
    const int64_t nn = (int64_t)n;
    int64_t r;
#pragma omp parallel for schedule(static) if (nn >= 64)
    for (r = 0; r < nn; r++) {
        float row[MAX_COLS];
        q4e_dequant_row(w->type, w->data + (r0 + (uint64_t)r) * w->row_bytes, row, w->ncols);
        double acc = 0.0;
        for (uint64_t i = 0; i < w->ncols; i++) acc += (double)row[i] * x[i];
        out[r] = (float)acc;
    }
}

static void mv(const q4e_mat *w, const float *x, float *out) { mv_rows(w, 0, w->nrows, x, out); }

static void row_f32(const q4e_mat *w, uint64_t r, float *out) {
    q4e_dequant_row(w->type, w->data + r * w->row_bytes, out, w->ncols);
}

static void rms(float *out, const float *x, const float *g, uint32_t n, float eps) {
    double ss = 0.0;
    for (uint32_t i = 0; i < n; i++) ss += (double)x[i] * x[i];
    const float scale = 1.0f / sqrtf((float)(ss / n) + eps);
    for (uint32_t i = 0; i < n; i++) out[i] = x[i] * scale * (g ? g[i] : 1.0f);
}

static void grouped_rms(float *out, const float *x, const float *g, uint32_t groups, uint32_t n, float eps) {
    for (uint32_t s = 0; s < groups; s++) rms(out + (uint64_t)s * n, x + (uint64_t)s * n, g ? g + (uint64_t)s * n : NULL, n, eps);
}

static void l2norm(float *x, uint32_t n) {
    double ss = 0.0;
    for (uint32_t i = 0; i < n; i++) ss += (double)x[i] * x[i];
    const float scale = 1.0f / sqrtf((float)ss + 1e-6f);
    for (uint32_t i = 0; i < n; i++) x[i] *= scale;
}

/* Text-only MRoPE: all three sections use the same position; pairs (i, i+half). */
static void rope(const q4e_config *c, float *x, uint32_t pos) {
    const uint32_t half = c->n_rot / 2u;
    for (uint32_t i = 0; i < half; i++) {
        const double theta = (double)pos * (double)c->rope_freq[i];
        const float cs = (float)cos(theta), sn = (float)sin(theta);
        const float x0 = x[i], x1 = x[i + half];
        x[i] = x0 * cs - x1 * sn;
        x[i + half] = x0 * sn + x1 * cs;
    }
}

void q4e_ref_init(q4e_ref_state *st, const q4e_model *m, uint32_t cap) {
    const q4e_config *c = &m->c;
    const uint64_t L = c->n_layer;
    const uint64_t conv_dim = (uint64_t)(2u * c->lin_k_heads + c->lin_v_heads) * c->lin_head_dim;
    const uint64_t hc_dim = (uint64_t)c->n_embd * c->n_hc;
    memset(st, 0, sizeof(*st));
    st->cap = cap;
    st->lin_state = q4e_calloc(L * c->lin_v_heads * c->lin_head_dim * c->lin_head_dim, sizeof(float));
    st->lin_hist = q4e_calloc(L * (c->lin_conv - 1u) * conv_dim, sizeof(float));
    st->ple_hist = q4e_calloc((uint64_t)(c->ple_conv - 1u) * c->ple_ngram * hc_dim, sizeof(float));
    for (int i = 0; i < 4; i++) st->ple_prev[i] = c->ple_eos_id;
    st->attn_k = q4e_calloc(L * cap * c->n_head_kv * c->head_dim, sizeof(float));
    st->attn_v = q4e_calloc(L * cap * c->n_head_kv * c->head_dim, sizeof(float));
    st->idx_k = q4e_calloc(L * cap * c->idx_head_dim, sizeof(float));
}

void q4e_ref_free(q4e_ref_state *st) {
    free(st->lin_state); free(st->lin_hist); free(st->ple_hist);
    free(st->attn_k); free(st->attn_v); free(st->idx_k);
    memset(st, 0, sizeof(*st));
}

/* Hyper-connection mixer: grouped RMS norm, low-rank sigmoid gate, mean over streams.
 * inj (2*sigmoid(w/hc)) is the scatter weight used by the following combine. */
static void hc_mix(const q4e_model *m, const float *R, const q4e_mat *norm, const q4e_mat *down,
                   const q4e_mat *up, const q4e_mat *inject, float *mixed, float *inj) {
    const q4e_config *c = &m->c;
    const uint32_t E = c->n_embd, hc = c->n_hc, rank = c->hc_rank, hc_dim = E * hc;
    float *xn = q4e_malloc(hc_dim * sizeof(float));
    float *lo = q4e_malloc(rank * sizeof(float));
    float *gate = q4e_malloc(hc_dim * sizeof(float));
    grouped_rms(xn, R, q4e_f32(norm), hc, E, c->rms_eps);
    mv(down, xn, lo);
    for (uint32_t r = 0; r < rank; r++) lo[r] = q4e_silu(lo[r] / (float)hc);
    mv(up, lo, gate);
    for (uint32_t d = 0; d < E; d++) {
        double acc = 0.0;
        for (uint32_t s = 0; s < hc; s++) {
            const uint32_t j = s * E + d;
            acc += (double)q4e_sigmoid(gate[j]) * xn[j];
        }
        mixed[d] = (float)(acc / hc);
    }
    if (inject && inj) {
        mv(inject, xn, inj);
        for (uint32_t s = 0; s < hc; s++) inj[s] = 2.0f * q4e_sigmoid(inj[s] / (float)hc);
    }
    free(gate); free(lo); free(xn);
}

static void hc_combine(const q4e_config *c, float *R, const float *out, const float *inj) {
    for (uint32_t s = 0; s < c->n_hc; s++) {
        float *dst = R + (uint64_t)s * c->n_embd;
        for (uint32_t d = 0; d < c->n_embd; d++) dst[d] += inj[s] * out[d];
    }
}

void q4e_ple_rows(const q4e_config *c, int32_t token, int32_t *prev, uint64_t *rows) {
    const uint32_t per = c->ple_heads_per_ngram;
    int32_t ctx[4];
    int cut = 0;
    ctx[0] = token;
    for (uint32_t s = 1; s < c->ple_ngram; s++) {
        const int32_t t = cut ? c->ple_eos_id : prev[s - 1];
        cut = cut || t == c->ple_eos_id;
        ctx[s] = cut ? c->ple_eos_id : t;
    }
    for (uint32_t n = 2; n <= c->ple_ngram; n++) {
        uint64_t mixed = (uint64_t)ctx[0] * c->ple_mult[0];
        for (uint32_t j = 1; j < n; j++) mixed ^= (uint64_t)ctx[j] * c->ple_mult[j];
        for (uint32_t g = 0; g < per; g++) {
            const uint32_t h = (n - 2u) * per + g;
            rows[h] = mixed % c->ple_head_vocab[h] + c->ple_head_offset[h];
        }
    }
    for (int s = 3; s > 0; s--) prev[s] = prev[s - 1];
    prev[0] = token;
}

static void ple(const q4e_model *m, const q4e_layer *l, q4e_ref_state *st, int32_t token, float *R) {
    const q4e_config *c = &m->c;
    const uint32_t E = c->n_embd, hc = c->n_hc, hc_dim = E * hc, K = c->ple_conv, ng = c->ple_ngram;
    const uint32_t hist_rows = (K - 1u) * ng;
    uint64_t rows[Q4E_MAX_PLE_HEADS];
    q4e_ple_rows(c, token, st->ple_prev, rows);

    float *emb = q4e_malloc(E * sizeof(float));
    for (uint32_t h = 0; h < c->ple_heads; h++) {
        if (rows[h] >= m->ngram.nrows) q4e_die("n-gram row out of range");
        row_f32(&m->ngram, rows[h], emb + (uint64_t)h * c->ple_head_dim);
    }
    float *key = q4e_malloc(hc_dim * sizeof(float)), *keyn = q4e_malloc(hc_dim * sizeof(float));
    float *query = q4e_malloc(hc_dim * sizeof(float)), *value = q4e_malloc(E * sizeof(float));
    float *gated = q4e_malloc(hc_dim * sizeof(float)), *normed = q4e_malloc(hc_dim * sizeof(float));
    mv(&l->ple_key, emb, key);
    grouped_rms(keyn, key, q4e_f32(&l->ple_norm_key), hc, E, c->rms_eps);
    grouped_rms(query, R, q4e_f32(&l->ple_norm_query), hc, E, c->rms_eps);
    mv(&l->ple_value, emb, value);
    for (uint32_t s = 0; s < hc; s++) {
        double dot = 0.0;
        for (uint32_t d = 0; d < E; d++) dot += (double)keyn[s * E + d] * query[s * E + d];
        float g = (float)(dot / sqrt((double)E));
        const float mag = sqrtf(fmaxf(fabsf(g), 1e-6f));
        g = q4e_sigmoid(g > 0.0f ? mag : (g < 0.0f ? -mag : 0.0f));
        for (uint32_t d = 0; d < E; d++) gated[s * E + d] = g * value[d];
    }
    grouped_rms(normed, gated, q4e_f32(&l->ple_norm_conv), hc, E, c->rms_eps);

    /* depthwise conv, kernel K dilated by the n-gram size: tap k reads (K-1-k)*ng back */
    float *cw = q4e_malloc((size_t)hc_dim * K * sizeof(float));
    for (uint32_t ch = 0; ch < hc_dim; ch++) row_f32(&l->ple_conv, ch, cw + (uint64_t)ch * K);
    for (uint32_t ch = 0; ch < hc_dim; ch++) {
        double acc = 0.0;
        for (uint32_t k = 0; k < K; k++) {
            const uint32_t back = (K - 1u - k) * ng;
            const float xk = back == 0 ? normed[ch] : st->ple_hist[(uint64_t)(hist_rows - back) * hc_dim + ch];
            acc += (double)cw[(uint64_t)ch * K + k] * xk;
        }
        R[ch] += gated[ch] + q4e_silu((float)acc);
    }
    memmove(st->ple_hist, st->ple_hist + hc_dim, (uint64_t)(hist_rows - 1u) * hc_dim * sizeof(float));
    memcpy(st->ple_hist + (uint64_t)(hist_rows - 1u) * hc_dim, normed, hc_dim * sizeof(float));
    free(cw); free(normed); free(gated); free(value); free(query); free(keyn); free(key); free(emb);
}

/* Gated DeltaNet step. */
static void linear_attn(const q4e_model *m, const q4e_layer *l, uint32_t il, q4e_ref_state *st,
                        const float *x, float *out) {
    const q4e_config *c = &m->c;
    const uint32_t Hk = c->lin_k_heads, Hv = c->lin_v_heads, D = c->lin_head_dim, K = c->lin_conv;
    const uint32_t k_dim = Hk * D, v_dim = Hv * D, conv_dim = 2u * k_dim + v_dim;
    float *qkv = q4e_malloc(conv_dim * sizeof(float)), *conv = q4e_malloc(conv_dim * sizeof(float));
    float *z = q4e_malloc(v_dim * sizeof(float)), *b = q4e_malloc(Hv * sizeof(float));
    float *a = q4e_malloc(Hv * sizeof(float)), *o = q4e_malloc(v_dim * sizeof(float));
    mv(&l->lin_qkv, x, qkv);
    mv(&l->lin_gate, x, z);
    mv(&l->lin_beta, x, b);
    mv(&l->lin_alpha, x, a);

    float *hist = st->lin_hist + (uint64_t)il * (K - 1u) * conv_dim;
    const float *cw = q4e_f32(&l->lin_conv);
    for (uint32_t ch = 0; ch < conv_dim; ch++) {
        double acc = (double)cw[(uint64_t)ch * K + (K - 1u)] * qkv[ch];
        for (uint32_t k = 0; k + 1u < K; k++) acc += (double)cw[(uint64_t)ch * K + k] * hist[(uint64_t)k * conv_dim + ch];
        conv[ch] = q4e_silu((float)acc);
    }
    memmove(hist, hist + conv_dim, (uint64_t)(K - 2u) * conv_dim * sizeof(float));
    memcpy(hist + (uint64_t)(K - 2u) * conv_dim, qkv, conv_dim * sizeof(float));

    float *q = conv, *k = conv + k_dim, *v = conv + 2u * k_dim;
    const float qscale = 1.0f / sqrtf((float)D);
    for (uint32_t h = 0; h < Hk; h++) {
        l2norm(q + h * D, D);
        l2norm(k + h * D, D);
        for (uint32_t i = 0; i < D; i++) q[h * D + i] *= qscale;
    }
    const float *A = q4e_f32(&l->lin_a), *dt = q4e_f32(&l->lin_dt_bias), *nw = q4e_f32(&l->lin_norm);
    const int32_t nHv = (int32_t)Hv;
    int32_t jj;
#pragma omp parallel for schedule(static)
    for (jj = 0; jj < nHv; jj++) {
        const uint32_t j = (uint32_t)jj;
        const uint32_t kh = j % Hk;
        const float g = expf(A[j] * q4e_softplus(a[j] + dt[j]));
        const float beta = q4e_sigmoid(b[j]);
        float *S = st->lin_state + ((uint64_t)il * Hv + j) * D * D; /* [dk][dv] */
        const float *qj = q + kh * D, *kj = k + kh * D, *vj = v + j * D;
        float *oj = o + j * D;
        for (uint32_t dv = 0; dv < D; dv++) {
            double kv = 0.0;
            for (uint32_t dk = 0; dk < D; dk++) {
                S[dk * D + dv] *= g;
                kv += (double)S[dk * D + dv] * kj[dk];
            }
            const float delta = (vj[dv] - (float)kv) * beta;
            double acc = 0.0;
            for (uint32_t dk = 0; dk < D; dk++) {
                S[dk * D + dv] += kj[dk] * delta;
                acc += (double)S[dk * D + dv] * qj[dk];
            }
            oj[dv] = (float)acc;
        }
        float tmp[256];
        rms(tmp, oj, nw, D, c->rms_eps);
        for (uint32_t dv = 0; dv < D; dv++) oj[dv] = tmp[dv] * q4e_sigmoid(z[j * D + dv]);
    }
    mv(&l->lin_out, o, out);
    free(o); free(a); free(b); free(z); free(conv); free(qkv);
}

/* QSA block selection: complete blocks of `ratio` tokens ranked by relu-summed
 * indexer scores (top idx_top_k/ratio blocks), plus the incomplete tail. */
static uint32_t qsa_select(const q4e_model *m, const q4e_layer *l, uint32_t il, q4e_ref_state *st,
                           const float *x, uint32_t pos, int32_t *sel) {
    const q4e_config *c = &m->c;
    const uint32_t ratio = c->idx_ratio, Di = c->idx_head_dim, Hi = c->idx_heads;
    const uint32_t k_blocks = c->idx_top_k / ratio;
    float *qi = q4e_malloc((uint64_t)Hi * Di * sizeof(float));
    float *kraw = st->idx_k + ((uint64_t)il * st->cap + pos) * Di;
    mv(&l->idx_q, x, qi);
    mv(&l->idx_k, x, kraw);
    const uint32_t n_vis = pos + 1u, n_blocks = n_vis / ratio;
    uint32_t n_sel = 0;
    if (n_blocks <= k_blocks) {
        for (uint32_t t = 0; t < n_vis; t++) sel[n_sel++] = (int32_t)t;
        free(qi);
        return n_sel;
    }
    const float *gq = q4e_f32(&l->idx_q_norm), *gk = q4e_f32(&l->idx_k_norm);
    for (uint32_t h = 0; h < Hi; h++) {
        float tmp[256];
        rms(tmp, qi + h * Di, gq, Di, c->rms_eps);
        rope(c, tmp, pos);
        memcpy(qi + h * Di, tmp, Di * sizeof(float));
    }
    float *score = q4e_malloc(n_blocks * sizeof(float));
    float pooled[256], key[256];
    for (uint32_t b = 0; b < n_blocks; b++) {
        for (uint32_t d = 0; d < Di; d++) {
            double acc = 0.0;
            for (uint32_t t = 0; t < ratio; t++) acc += st->idx_k[((uint64_t)il * st->cap + b * ratio + t) * Di + d];
            pooled[d] = (float)(acc / ratio);
        }
        rms(key, pooled, gk, Di, c->rms_eps);
        rope(c, key, b * ratio);
        double sum = 0.0;
        for (uint32_t h = 0; h < Hi; h++) {
            double dot = 0.0;
            for (uint32_t d = 0; d < Di; d++) dot += (double)qi[h * Di + d] * key[d];
            if (dot > 0.0) sum += dot;
        }
        score[b] = (float)sum;
    }
    uint8_t *taken = q4e_calloc(n_blocks, 1);
    for (uint32_t i = 0; i < k_blocks; i++) {
        int64_t best = -1;
        for (uint32_t b = 0; b < n_blocks; b++) {
            if (taken[b]) continue;
            if (best < 0 || score[b] > score[best]) best = b;
        }
        taken[best] = 1;
    }
    for (uint32_t b = 0; b < n_blocks; b++) {
        if (!taken[b]) continue;
        for (uint32_t t = 0; t < ratio; t++) sel[n_sel++] = (int32_t)(b * ratio + t);
    }
    for (uint32_t t = n_blocks * ratio; t < n_vis; t++) sel[n_sel++] = (int32_t)t;
    free(taken); free(score); free(qi);
    return n_sel;
}

static void attention(const q4e_model *m, const q4e_layer *l, uint32_t il, q4e_ref_state *st,
                      const float *x, uint32_t pos, float *out) {
    const q4e_config *c = &m->c;
    const uint32_t H = c->n_head, Hkv = c->n_head_kv, D = c->head_dim, q_dim = H * D, kv_dim = Hkv * D;
    if (pos >= st->cap) q4e_die("context capacity exceeded");
    float *qg = q4e_malloc(2u * q_dim * sizeof(float)), *q = q4e_malloc(q_dim * sizeof(float));
    float *gate = q4e_malloc(q_dim * sizeof(float)), *o = q4e_malloc(q_dim * sizeof(float));
    float *kc = st->attn_k + ((uint64_t)il * st->cap + pos) * kv_dim;
    float *vc = st->attn_v + ((uint64_t)il * st->cap + pos) * kv_dim;
    mv(&l->attn_q, x, qg);
    mv(&l->attn_k, x, kc);
    mv(&l->attn_v, x, vc);
    const float *gqn = q4e_f32(&l->attn_q_norm), *gkn = q4e_f32(&l->attn_k_norm);
    for (uint32_t h = 0; h < H; h++) {
        rms(q + h * D, qg + (uint64_t)h * 2u * D, gqn, D, c->rms_eps);
        rope(c, q + h * D, pos);
        memcpy(gate + h * D, qg + (uint64_t)h * 2u * D + D, D * sizeof(float));
    }
    for (uint32_t h = 0; h < Hkv; h++) {
        float tmp[512];
        rms(tmp, kc + h * D, gkn, D, c->rms_eps);
        rope(c, tmp, pos);
        memcpy(kc + h * D, tmp, D * sizeof(float));
    }
    int32_t *sel = q4e_malloc((uint64_t)(pos + 1u) * sizeof(int32_t));
    const uint32_t n_sel = qsa_select(m, l, il, st, x, pos, sel);
    const float scale = 1.0f / sqrtf((float)D);
    const int32_t nH = (int32_t)H;
    int32_t hh;
#pragma omp parallel for schedule(static)
    for (hh = 0; hh < nH; hh++) {
        const uint32_t h = (uint32_t)hh, kvh = h / (H / Hkv);
        float *p = q4e_malloc(n_sel * sizeof(float));
        float mx = -FLT_MAX;
        for (uint32_t i = 0; i < n_sel; i++) {
            const float *kt = st->attn_k + ((uint64_t)il * st->cap + (uint32_t)sel[i]) * kv_dim + kvh * D;
            double dot = 0.0;
            for (uint32_t d = 0; d < D; d++) dot += (double)q[h * D + d] * kt[d];
            p[i] = (float)dot * scale;
            if (p[i] > mx) mx = p[i];
        }
        double sum = 0.0;
        for (uint32_t i = 0; i < n_sel; i++) { p[i] = expf(p[i] - mx); sum += p[i]; }
        for (uint32_t d = 0; d < D; d++) {
            double acc = 0.0;
            for (uint32_t i = 0; i < n_sel; i++) {
                const float *vt = st->attn_v + ((uint64_t)il * st->cap + (uint32_t)sel[i]) * kv_dim + kvh * D;
                acc += (double)p[i] * vt[d];
            }
            o[h * D + d] = (float)(acc / sum) * q4e_sigmoid(gate[h * D + d]);
        }
        free(p);
    }
    mv(&l->attn_out, o, out);
    free(sel); free(o); free(gate); free(q); free(qg);
}

static void moe(const q4e_model *m, const q4e_layer *l, const float *x, float *out) {
    const q4e_config *c = &m->c;
    const uint32_t E = c->n_embd, NE = c->n_expert, K = c->n_expert_used, F = c->n_ff_exp;
    float *logits = q4e_malloc(NE * sizeof(float));
    double *prob = q4e_malloc(NE * sizeof(double));
    float *g = q4e_malloc(F * sizeof(float)), *u = q4e_malloc(F * sizeof(float)), *y = q4e_malloc(E * sizeof(float));
    mv(&l->router, x, logits);
    double mx = -DBL_MAX, sum = 0.0;
    for (uint32_t e = 0; e < NE; e++) if (logits[e] > mx) mx = logits[e];
    for (uint32_t e = 0; e < NE; e++) { prob[e] = exp((double)logits[e] - mx); sum += prob[e]; }
    for (uint32_t e = 0; e < NE; e++) prob[e] /= sum;
    int32_t sel[64];
    double wsum = 0.0;
    for (uint32_t i = 0; i < K; i++) {
        int32_t best = -1;
        for (uint32_t e = 0; e < NE; e++) {
            int used = 0;
            for (uint32_t j = 0; j < i; j++) used |= sel[j] == (int32_t)e;
            if (!used && (best < 0 || prob[e] > prob[best])) best = (int32_t)e;
        }
        sel[i] = best;
        wsum += prob[best];
    }
    for (uint32_t d = 0; d < E; d++) out[d] = 0.0f;
    for (uint32_t i = 0; i < K; i++) {
        const uint32_t e = (uint32_t)sel[i];
        const float wgt = (float)(prob[e] / wsum);
        mv_rows(&l->gate_exps, (uint64_t)e * F, F, x, g);
        mv_rows(&l->up_exps, (uint64_t)e * F, F, x, u);
        for (uint32_t f = 0; f < F; f++) g[f] = q4e_silu(g[f]) * u[f];
        mv_rows(&l->down_exps, (uint64_t)e * E, E, g, y);
        for (uint32_t d = 0; d < E; d++) out[d] += wgt * y[d];
    }
    const uint32_t Fs = c->n_ff_shexp;
    float *gs = q4e_malloc(Fs * sizeof(float)), *us = q4e_malloc(Fs * sizeof(float));
    mv(&l->shexp_gate, x, gs);
    mv(&l->shexp_up, x, us);
    for (uint32_t f = 0; f < Fs; f++) gs[f] = q4e_silu(gs[f]) * us[f];
    mv(&l->shexp_down, gs, y);
    float sg;
    mv(&l->shexp_gate_inp, x, &sg);
    sg = q4e_sigmoid(sg);
    for (uint32_t d = 0; d < E; d++) out[d] += sg * y[d];
    free(us); free(gs); free(y); free(u); free(g); free(prob); free(logits);
}

void (*q4e_ref_hook)(uint32_t step, const float *R, void *ctx);
void *q4e_ref_hook_ctx;

void q4e_ref_forward(const q4e_model *m, q4e_ref_state *st, int32_t token, uint32_t pos, float *logits) {
    const q4e_config *c = &m->c;
    const uint32_t E = c->n_embd, hc = c->n_hc, hc_dim = E * hc;
    if (token < 0 || (uint32_t)token >= c->n_vocab) q4e_die("token id out of range");
    float *R = q4e_malloc(hc_dim * sizeof(float));
    float *mixed = q4e_malloc(E * sizeof(float)), *blk = q4e_malloc(E * sizeof(float));
    float inj[16];
    row_f32(&m->token_embd, (uint64_t)token, R);
    for (uint32_t s = 1; s < hc; s++) memcpy(R + (uint64_t)s * E, R, E * sizeof(float));
    for (uint32_t il = 0; il < c->n_trunk; il++) {
        const q4e_layer *l = &m->layer[il];
        if (il == c->ple_layer) ple(m, l, st, token, R);
        hc_mix(m, R, &l->hc_attn_norm, &l->hc_attn_down, &l->hc_attn_up, &l->hc_attn_inject, mixed, inj);
        if (q4e_layer_is_linear(c, il)) linear_attn(m, l, il, st, mixed, blk);
        else attention(m, l, il, st, mixed, pos, blk);
        hc_combine(c, R, blk, inj);
        if (q4e_ref_hook) q4e_ref_hook(2 * il, R, q4e_ref_hook_ctx);
        hc_mix(m, R, &l->hc_ffn_norm, &l->hc_ffn_down, &l->hc_ffn_up, &l->hc_ffn_inject, mixed, inj);
        moe(m, l, mixed, blk);
        hc_combine(c, R, blk, inj);
        if (q4e_ref_hook) q4e_ref_hook(2 * il + 1, R, q4e_ref_hook_ctx);
    }
    if (logits) {
        hc_mix(m, R, &m->output_hc_norm, &m->output_hc_down, &m->output_hc_up, NULL, mixed, NULL);
        mv(&m->output, mixed, logits);
    }
    free(blk); free(mixed); free(R);
}
