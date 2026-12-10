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

/* ------------------------------------------------------------------ grouped MoE for many tokens
 * The (token, expert) items are grouped by expert, so a chunk of an expert's rows is read from RAM once and
 * dotted with every token routed to it while it sits in L1/L2: in a long prompt an expert has tens of tokens,
 * and the work turns from memory-bound into compute-bound. Units, in order, from one atomic counter:
 *   Q. quantize the x of one token;
 *   A. GB_GU rows of gate or up of expert g for all its items (waits for Q); the unit that completes a
 *      256-block of g computes h = silu(g) * u of that block for all items of g;
 *   B. GB_DN rows of down of expert g for all its items (waits for h of g);
 *   C. out[t] = sum of w y over the items of token t (waits for the down of t's experts). */
#define GB_GU 32
#define GB_DN 64

struct q4e_moe_big {
    uint32_t E, F, maxt, K;
    q8k_block *xq;                /* maxt * E/256 */
    q8k_block *hq;                /* items * F/256 */
    float *gu, *y;                /* items * 2F, items * E */
    int32_t *item_tok, *item_of;  /* per item: token; per (token, k): item or -1 */
    float *item_w;
    int32_t *gx, *gstart, *gn;    /* active experts: id, first item, item count */
    volatile int64_t *blk, *ready, *ddone, *qdone;
};

q4e_moe_big *q4e_moe_big_new(uint32_t E, uint32_t F, uint32_t maxt, uint32_t K) {
    if (E % 256 || F % 256 || F / 256 > MAXB) q4e_die("moe: E and F must be multiples of 256 (F <= 4096)");
    q4e_moe_big *s = q4e_calloc(1, sizeof(*s));
    const size_t items = (size_t)maxt * K, NE = 4096;
    s->E = E; s->F = F; s->maxt = maxt; s->K = K;
    s->xq = _mm_malloc((size_t)maxt * (E / 256) * sizeof(q8k_block), 64);
    s->hq = _mm_malloc(items * (F / 256) * sizeof(q8k_block), 64);
    s->gu = _mm_malloc(items * 2 * F * sizeof(float), 64);
    s->y = _mm_malloc(items * E * sizeof(float), 64);
    s->item_tok = q4e_malloc(items * sizeof(int32_t)); s->item_of = q4e_malloc(items * sizeof(int32_t));
    s->item_w = q4e_malloc(items * sizeof(float));
    s->gx = q4e_malloc(NE * sizeof(int32_t)); s->gstart = q4e_malloc(NE * sizeof(int32_t)); s->gn = q4e_malloc(NE * sizeof(int32_t));
    s->blk = _mm_malloc(NE * MAXB * PAD * sizeof(int64_t), 64);
    s->ready = _mm_malloc(NE * PAD * sizeof(int64_t), 64);
    s->ddone = _mm_malloc(NE * PAD * sizeof(int64_t), 64);
    s->qdone = _mm_malloc(PAD * sizeof(int64_t), 64);
    return s;
}

typedef struct {
    q4e_pool *pool;
    q4e_moe_big *s;
    const q4e_moe_w *w;
    int nt, ng, K;
    const float *x; uint32_t ldx;
    float *out; uint32_t ldo;
    q4e_dot_fn dot_g, dot_u; q4e_dot2_fn dot_d;
    int gate_layout, down_layout;
    int64_t nq, na, nb, nc;
} big_job;

static void big_worker(void *arg, int tid, int nth) {
    big_job *j = arg;
    q4e_moe_big *s = j->s;
    const uint32_t E = s->E, F = s->F, nbf = F / 256, nbe = E / 256;
    const int64_t per_gu = 2 * F / GB_GU, per_dn = (E + GB_DN - 1) / GB_DN, a_per_blk = 2 * 256 / GB_GU;
    (void)tid; (void)nth;
    for (;;) {
        int64_t u = q4e_pool_next(j->pool, 0, 1);
        if (u < j->nq) {
            q8k_quantize_avx(j->x + (size_t)u * j->ldx, s->xq + (size_t)u * nbe, E);
            q4e_prepare_x(j->gate_layout, s->xq + (size_t)u * nbe, nbe);
            q4e_atomic_add(s->qdone, 1);
            continue;
        }
        u -= j->nq;
        if (u < j->na) {
            while (q4e_atomic_load(s->qdone) < j->nq) q4e_cpu_relax();
            const int g = (int)(u / per_gu), c = (int)(u % per_gu);
            const int is_up = c >= per_gu / 2;
            const uint32_t f0 = (uint32_t)(c % (per_gu / 2)) * GB_GU, bk = f0 / 256;
            const q4e_mat *m = is_up ? &j->w->up : &j->w->gate;
            const q4e_dot_fn dot = is_up ? j->dot_u : j->dot_g;
            const uint8_t *base = m->data + ((uint64_t)s->gx[g] * F + f0) * m->row_bytes;
            const int i0 = s->gstart[g], n = s->gn[g];
            for (int r = 0; r < GB_GU; r++) {
                const uint8_t *row = base + (uint64_t)r * m->row_bytes;
                if (r + 4 < GB_GU) prefetch_row(row + 4 * m->row_bytes, m->row_bytes);
                for (int i = i0; i < i0 + n; i++)
                    s->gu[(size_t)i * 2 * F + (is_up ? F : 0) + f0 + r] = dot(row, s->xq + (size_t)s->item_tok[i] * nbe, nbe);
            }
            if (q4e_atomic_add(&s->blk[((size_t)g * MAXB + bk) * PAD], GB_GU) + GB_GU == 512) {
                for (int i = i0; i < i0 + n; i++) {
                    const float *gg = s->gu + (size_t)i * 2 * F + 256 * bk;
                    q8k_block *h = s->hq + (size_t)i * nbf + bk;
                    q4e_silu_mul_quantize(gg, gg + F, h, 256);
                    q4e_prepare_x(j->down_layout, h, 1);
                }
                q4e_atomic_add(&s->ready[g * PAD], 1);
            }
            (void)a_per_blk;
            continue;
        }
        u -= j->na;
        if (u < j->nb) {
            const int g = (int)(u / per_dn);
            const uint32_t d0 = (uint32_t)(u % per_dn) * GB_DN;
            const int n = (int)(d0 + GB_DN <= E ? GB_DN : E - d0);
            while (q4e_atomic_load(&s->ready[g * PAD]) < nbf) q4e_cpu_relax();
            for (int i = s->gstart[g]; i < s->gstart[g] + s->gn[g]; i++)
                rows(&j->w->down, j->dot_d, (uint64_t)s->gx[g] * E + d0, n, s->hq + (size_t)i * nbf, nbf, s->y + (size_t)i * E + d0);
            q4e_atomic_add(&s->ddone[g * PAD], 1);
            continue;
        }
        u -= j->nb;
        if (u < j->nc) {
            const int t = (int)u;
            float *o = j->out + (size_t)t * j->ldo;
            int any = 0;
            for (int k = 0; k < j->K; k++) {
                const int i = s->item_of[t * j->K + k];
                if (i < 0) continue;
                /* the expert of item i: its group holds i */
                int lo = 0, hi = j->ng - 1;
                while (lo < hi) { const int mid = (lo + hi + 1) / 2; if (s->gstart[mid] <= i) lo = mid; else hi = mid - 1; }
                while (q4e_atomic_load(&s->ddone[lo * PAD]) < per_dn) q4e_cpu_relax();
                const float wv = s->item_w[i];
                const float *yy = s->y + (size_t)i * E;
                if (!any) for (uint32_t d = 0; d < E; d += 8) _mm256_storeu_ps(o + d, _mm256_mul_ps(_mm256_set1_ps(wv), _mm256_load_ps(yy + d)));
                else for (uint32_t d = 0; d < E; d += 8) _mm256_storeu_ps(o + d, _mm256_fmadd_ps(_mm256_set1_ps(wv), _mm256_load_ps(yy + d), _mm256_loadu_ps(o + d)));
                any = 1;
            }
            if (!any) memset(o, 0, E * sizeof(float));
            continue;
        }
        break;
    }
}

void q4e_moe_grouped(q4e_pool *pool, q4e_moe_big *s, const q4e_moe_w *w, int nt, const float *x, uint32_t ldx,
                     const int32_t *ids, const float *wgt, int K, float *out, uint32_t ldo) {
    if ((uint32_t)nt > s->maxt || (uint32_t)K > s->K) q4e_die("moe: grouped call too large");
    const uint32_t E = s->E, F = s->F, nbf = F / 256;
    const uint32_t NE = (uint32_t)(w->gate.nrows / F);
    if (NE > 4096) q4e_die("moe: too many experts");
    /* counting sort of the CPU items by expert */
    static int32_t cnt[4096], pos[4096];
    memset(cnt, 0, NE * sizeof(int32_t));
    for (int t = 0; t < nt; t++)
        for (int k = 0; k < K; k++) { const int32_t id = ids[t * K + k]; if (id >= 0) cnt[id]++; }
    int ng = 0, items = 0;
    for (uint32_t e = 0; e < NE; e++)
        if (cnt[e]) { s->gx[ng] = (int32_t)e; s->gstart[ng] = items; s->gn[ng] = cnt[e]; pos[e] = items; items += cnt[e]; ng++; }
    for (int t = 0; t < nt; t++)
        for (int k = 0; k < K; k++) {
            const int32_t id = ids[t * K + k];
            if (id < 0) { s->item_of[t * K + k] = -1; continue; }
            const int i = pos[id]++;
            s->item_tok[i] = t; s->item_w[i] = wgt[t * K + k]; s->item_of[t * K + k] = i;
        }
    big_job j = { pool, s, w, nt, ng, K, x, ldx, out, ldo, q4e_dot_for(w->gate.type), q4e_dot_for(w->up.type), q4e_dot2_for(w->down.type),
                  q4e_x_layout(w->gate.type), q4e_x_layout(w->down.type), 0, 0, 0, 0 };
    if (!j.dot_g || !j.dot_u || !j.dot_d) q4e_die("moe: unsupported expert weight type");
    j.nq = items ? nt : 0;
    j.na = (int64_t)ng * (2 * F / GB_GU);
    j.nb = (int64_t)ng * ((E + GB_DN - 1) / GB_DN);
    j.nc = nt;
    for (int g = 0; g < ng; g++) {
        s->ready[g * PAD] = 0; s->ddone[g * PAD] = 0;
        for (uint32_t b = 0; b < nbf; b++) s->blk[((size_t)g * MAXB + b) * PAD] = 0;
    }
    s->qdone[0] = 0;
    q4e_pool_reset_counters(pool);
    q4e_pool_run(pool, big_worker, &j);
}
