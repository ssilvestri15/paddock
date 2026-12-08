/* Routed MoE on CPU as one barrier-free work queue on a pinned pool.
 *
 * Units, handed out in order by one atomic counter:
 *   A. gate/up chunks: GU_CHUNK rows of gate or up for (expert i, 256-block bk) against
 *      q8k(x). The worker that completes the last chunk of (i, bk) computes
 *      h = silu(g) * u for that block and quantizes it, then marks it ready.
 *   B. down chunks: DOWN_CHUNK rows of expert i's down matrix against q8k(h_i), into y_i.
 *      A worker that draws one before h_i is ready spins (rare: every A unit of expert i
 *      was handed out earlier).
 * Worker 0 then sums out = sum_i w_i y_i. Slow E cores simply draw fewer units. */
#include "cpu_moe.h"
#include "cpu_kernels.h"
#include "util.h"
#include <immintrin.h>
#include <string.h>

#ifndef GU_CHUNK
#define GU_CHUNK 64
#endif
#ifndef DOWN_CHUNK
#define DOWN_CHUNK 64
#endif
#ifndef MOE_PF
#define MOE_PF 8   /* rows of software prefetch distance */
#endif

#define MAXB 16    /* max 256-blocks in F */
#define MAXT 8     /* tokens per call */

struct q4e_moe_scratch {
    uint32_t E, F;
    q8k_block *xq;            /* MAXT * E/256 blocks */
    q8k_block *hq;            /* K * F/256 blocks */
    float *gu;                /* K * 2F */
    float *y;                 /* K * E */
    volatile int64_t *blk_done;   /* K * nbf, rows finished (2 * 256 when complete); padded */
    volatile int64_t *exp_ready;  /* K, blocks of h ready; padded */
};

#define PAD 8  /* int64 per cache line */

double q4e_moe_prof[4];

q4e_moe_scratch *q4e_moe_scratch_new(uint32_t E, uint32_t F) {
    if (E % 256 || F % 256 || F / 256 > MAXB) q4e_die("moe: E and F must be multiples of 256 (F <= 4096)");
    q4e_moe_scratch *s = q4e_calloc(1, sizeof(*s));
    s->E = E; s->F = F;
    s->xq = _mm_malloc((size_t)MAXT * (E / 256) * sizeof(q8k_block), 64);
    s->hq = _mm_malloc((size_t)Q4E_MOE_MAX_ITEMS * (F / 256) * sizeof(q8k_block), 64);
    s->gu = _mm_malloc((size_t)Q4E_MOE_MAX_ITEMS * 2 * F * sizeof(float), 64);
    s->y = _mm_malloc((size_t)Q4E_MOE_MAX_ITEMS * E * sizeof(float), 64);
    s->blk_done = _mm_malloc((size_t)Q4E_MOE_MAX_ITEMS * MAXB * PAD * sizeof(int64_t), 64);
    s->exp_ready = _mm_malloc((size_t)Q4E_MOE_MAX_ITEMS * PAD * sizeof(int64_t), 64);
    return s;
}

void q4e_moe_scratch_free(q4e_moe_scratch *s) {
    if (!s) return;
    _mm_free(s->xq); _mm_free(s->hq); _mm_free(s->gu); _mm_free(s->y);
    _mm_free((void *)s->blk_done); _mm_free((void *)s->exp_ready);
    free(s);
}

static inline void prefetch_row(const uint8_t *p, uint64_t n) {
    for (uint64_t o = 0; o < n; o += 64) _mm_prefetch((const char *)p + o, _MM_HINT_T0);
}

typedef struct {
    q4e_pool *pool;
    q4e_moe_scratch *s;
    const q4e_moe_w *w;
    const int32_t *ids;
    const uint8_t *tok;       /* token of each item */
    int K;
    q4e_dot_fn dot_g, dot_u; q4e_dot2_fn dot_d;
    int down_layout;
    int64_t n_a, n_b;         /* unit counts */
} moe_job;

/* Rows [r0, r1) of matrix m for expert e, results to out[0..r1-r0). */
static void rows1(const q4e_mat *m, q4e_dot_fn dot, uint64_t first, int n, const q8k_block *x, uint64_t nb, float *out) {
    const uint8_t *base = m->data + first * m->row_bytes;
    const uint64_t rb = m->row_bytes;
    for (int r = 0; r < n; r++) {
        if (MOE_PF && r + MOE_PF < n) prefetch_row(base + (uint64_t)(r + MOE_PF) * rb, rb);
        out[r] = dot(base + (uint64_t)r * rb, x, nb);
    }
}

static void rows(const q4e_mat *m, q4e_dot2_fn dot2, uint64_t first, int n, const q8k_block *x, uint64_t nb, float *out) {
    const uint8_t *base = m->data + first * m->row_bytes;
    const uint64_t rb = m->row_bytes;
    for (int r = 0; r < n; r += 2) {   /* n is even */
        if (MOE_PF && r + MOE_PF < n) prefetch_row(base + (uint64_t)(r + MOE_PF) * rb, 2 * rb);
        dot2(base + (uint64_t)r * rb, rb, x, nb, out + r);
    }
}

static void moe_worker(void *arg, int tid, int nth) {
    moe_job *j = arg;
    q4e_moe_scratch *s = j->s;
    const uint32_t E = s->E, F = s->F, nbf = F / 256;
    const int64_t per_blk = 2 * 256 / GU_CHUNK;           /* A units per (i, bk) */
    const int64_t per_exp_b = (E + DOWN_CHUNK - 1) / DOWN_CHUNK;
    (void)tid; (void)nth;
    for (;;) {
        const int64_t u = q4e_pool_next(j->pool, 0, 1);
        if (u < j->n_a) {
            const int64_t ib = u / per_blk, c = u % per_blk;   /* ib = i * nbf + bk */
            const int i = (int)(ib / nbf), bk = (int)(ib % nbf);
            const int is_up = c >= per_blk / 2;
            const uint32_t f0 = (uint32_t)(256 * bk + (c % (per_blk / 2)) * GU_CHUNK);
            const q4e_mat *m = is_up ? &j->w->up : &j->w->gate;
            float *out = s->gu + (size_t)i * 2 * F + (is_up ? F : 0) + f0;
            rows1(m, is_up ? j->dot_u : j->dot_g, (uint64_t)j->ids[i] * F + f0, GU_CHUNK, s->xq + (size_t)j->tok[i] * (E / 256), E / 256, out);
            if (q4e_atomic_add(&s->blk_done[ib * PAD], GU_CHUNK) + GU_CHUNK == 512) {
                const float *g = s->gu + (size_t)i * 2 * F + 256 * bk;
                q8k_block *h = s->hq + (size_t)i * nbf + bk;
                q4e_silu_mul_quantize(g, g + F, h, 256);
                q4e_prepare_x(j->down_layout, h, 1);
                q4e_atomic_add(&s->exp_ready[i * PAD], 1);
            }
        } else if (u < j->n_a + j->n_b) {
            const int64_t v = u - j->n_a;
            const int i = (int)(v / per_exp_b);
            const uint32_t d0 = (uint32_t)(v % per_exp_b) * DOWN_CHUNK;
            const int n = (int)(d0 + DOWN_CHUNK <= E ? DOWN_CHUNK : E - d0);   /* E % 256 == 0: even */
            while (q4e_atomic_load(&s->exp_ready[i * PAD]) < nbf) q4e_cpu_relax();
#ifdef DOWN_SINGLE
            rows1(&j->w->down, q4e_dot_for(j->w->down.type),
#else
            rows(&j->w->down, j->dot_d,
#endif
                (uint64_t)j->ids[i] * E + d0, n, s->hq + (size_t)i * nbf, nbf, s->y + (size_t)i * E + d0);
        } else break;
    }
}

/* nt tokens at once: token t has x[t], K[t] experts ids[t][..], weights wgt[t][..], output out[t]. */
void q4e_moe_routed_multi(q4e_pool *pool, q4e_moe_scratch *s, const q4e_moe_w *w, int nt,
                          const float *const *x, const int32_t *const *ids_t, const float *const *wgt_t, const int *K_t, float *const *out) {
    if (nt > MAXT) q4e_die("moe: too many tokens");
    const uint32_t E = s->E, F = s->F, nbf = F / 256;
    int32_t ids[Q4E_MOE_MAX_ITEMS]; uint8_t tok[Q4E_MOE_MAX_ITEMS];
    int K = 0;
    for (int t = 0; t < nt; t++)
        for (int k = 0; k < K_t[t]; k++) {
            if (K >= Q4E_MOE_MAX_ITEMS) q4e_die("moe: too many experts");
            ids[K] = ids_t[t][k]; tok[K] = (uint8_t)t; K++;
        }
    moe_job j = { pool, s, w, ids, tok, K, q4e_dot_for(w->gate.type), q4e_dot_for(w->up.type), q4e_dot2_for(w->down.type),
                  q4e_x_layout(w->down.type), 0, 0 };
    if (!j.dot_g || !j.dot_u || !j.dot_d) q4e_die("moe: unsupported expert weight type");
    if (q4e_x_layout(w->gate.type) != q4e_x_layout(w->up.type)) q4e_die("moe: gate/up layouts differ");
    j.n_a = (int64_t)K * nbf * (2 * 256 / GU_CHUNK);
    j.n_b = (int64_t)K * ((E + DOWN_CHUNK - 1) / DOWN_CHUNK);
    for (int t = 0; t < nt; t++) {
        if (!K_t[t]) continue;
        q8k_quantize_avx(x[t], s->xq + (size_t)t * (E / 256), E);
        q4e_prepare_x(q4e_x_layout(w->gate.type), s->xq + (size_t)t * (E / 256), E / 256);
    }
    for (int i = 0; i < K; i++) {
        s->exp_ready[i * PAD] = 0;
        for (uint32_t b = 0; b < nbf; b++) s->blk_done[((size_t)i * nbf + b) * PAD] = 0;
    }
    if (K) { q4e_pool_reset_counters(pool); q4e_pool_run(pool, moe_worker, &j); }
    /* out[t] = sum over its items of w_i y_i */
    int i0 = 0;
    for (int t = 0; t < nt; t++) {
        const int k = K_t[t];
        if (!k) { memset(out[t], 0, E * sizeof(float)); continue; }
        const float *wg = wgt_t[t];
        for (uint32_t d = 0; d < E; d += 8) {
            __m256 acc = _mm256_mul_ps(_mm256_set1_ps(wg[0]), _mm256_load_ps(s->y + (size_t)i0 * E + d));
            for (int i = 1; i < k; i++) acc = _mm256_fmadd_ps(_mm256_set1_ps(wg[i]), _mm256_load_ps(s->y + (size_t)(i0 + i) * E + d), acc);
            _mm256_storeu_ps(out[t] + d, acc);
        }
        i0 += k;
    }
}

void q4e_moe_routed(q4e_pool *pool, q4e_moe_scratch *s, const q4e_moe_w *w,
                    const float *x, const int32_t *ids, const float *wgt, int K, float *out) {
    if (K > Q4E_MOE_MAX_K) q4e_die("moe: too many experts");
    q4e_moe_routed_multi(pool, s, w, 1, &x, &ids, &wgt, &K, &out);
}
