/* M2 test bench for the CPU expert path.
 *
 *   q4moe -m MODEL --test            kernel and routed-MoE correctness on real weights
 *   q4moe -m MODEL --bench [opts]    40 layers x 8 experts per token, ms and GB/s
 *       --pool N      experts per layer kept resident and sampled from (default 24)
 *       --threads L   comma list of thread counts to sweep (default: all selected cores)
 *       --cores S     p, pe, pes, all (P / P+E / P+E+SMT / everything; default pe)
 *       --copy        copy the pool into a private, locked buffer (large pages if allowed)
 *       --tokens T    timed tokens per configuration (default 200)
 */
#include "../src/cpu_kernels.h"
#include "../src/cpu_moe.h"
#include "../src/model.h"
#include "../src/quant.h"
#include "../src/threads.h"
#include "../src/util.h"
#include <immintrin.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#pragma comment(lib, "advapi32.lib")
static double now_s(void) {
    static LARGE_INTEGER f;
    LARGE_INTEGER c;
    if (!f.QuadPart) QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart / (double)f.QuadPart;
}
#else
#include <time.h>
static double now_s(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
#endif

static uint64_t rng = 0x9E3779B97F4A7C15ull;
static uint64_t rnd(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; }
static float rndn(void) { /* approx N(0,1) */
    float s = 0; for (int i = 0; i < 12; i++) s += (float)(rnd() >> 40) / (float)(1ull << 24);
    return s - 6.0f;
}

/* ------------------------------------------------------------------ test */

static double dot_ref(const q4e_mat *m, uint64_t row, const float *x) {
    float buf[8192];
    q4e_dequant_row(m->type, m->data + row * m->row_bytes, buf, m->ncols);
    double a = 0; for (uint64_t i = 0; i < m->ncols; i++) a += (double)buf[i] * x[i];
    return a;
}

static void test_dots(const q4e_mat *m, const char *name) {
    const uint64_t n = m->ncols, nb = n / 256;
    float *x = q4e_malloc(n * sizeof(float)), *xd = q4e_malloc(n * sizeof(float));
    q8k_block *xq = q4e_malloc(nb * sizeof(q8k_block));
    for (uint64_t i = 0; i < n; i++) x[i] = rndn();
    q8k_quantize(x, xq, n);
    q8k_dequantize(xq, xd, n);
    q8k_block *xp = q4e_malloc(nb * sizeof(q8k_block));
    memcpy(xp, xq, nb * sizeof(q8k_block));
    q4e_prepare_x(q4e_x_layout(m->type), xp, nb);
    q4e_dot_fn fs = q4e_dot_scalar_for(m->type), fv = q4e_dot_for(m->type);
    double max_sv = 0, max_q = 0, sum_abs = 0;
    const int rows = 2000;
    for (int k = 0; k < rows; k++) {
        const uint64_t r = rnd() % m->nrows;
        const uint8_t *p = m->data + r * m->row_bytes;
        const double s = fs(p, xq, nb), v = fv(p, xp, nb);
        const double exact_q = dot_ref(m, r, xd), exact = dot_ref(m, r, x);
        sum_abs += fabs(exact);
        if (fabs(s - v) > max_sv) max_sv = fabs(s - v);
        if (fabs(v - exact_q) > max_q) max_q = fabs(v - exact_q);
        (void)exact;
    }
    printf("  %-10s %-7s simd-vs-scalar max %.2e | simd-vs-float(qx) max %.2e | mean |dot| %.3f\n",
           name, gg_type_name(m->type), max_sv, max_q, sum_abs / rows);
    free(x); free(xd); free(xq); free(xp);
}

/* Kernel throughput with the rows hot in L2 (no DRAM): bytes of weights per second. */
static void kbench(const q4e_mat *m, const char *name) {
    const uint64_t nb = m->ncols / 256, R = 128;
    q8k_block *xq = q4e_malloc(nb * sizeof(q8k_block));
    float *x = q4e_malloc(m->ncols * sizeof(float));
    for (uint64_t i = 0; i < m->ncols; i++) x[i] = rndn();
    q8k_quantize(x, xq, m->ncols);
    q4e_prepare_x(q4e_x_layout(m->type), xq, nb);
    q4e_dot_fn f = q4e_dot_for(m->type);
    volatile float sink = 0;
    const int reps = 2000;
    for (uint64_t r = 0; r < R; r++) sink += f(m->data + r * m->row_bytes, xq, nb);
    const double t0 = now_s();
    for (int k = 0; k < reps; k++)
        for (uint64_t r = 0; r < R; r++) sink += f(m->data + r * m->row_bytes, xq, nb);
    const double dt = now_s() - t0;
    printf("  %-10s %-7s %4llu cols: %.1f GB/s per thread, %.1f ns per 256-block\n", name, gg_type_name(m->type),
           (unsigned long long)m->ncols, (double)reps * R * m->row_bytes / dt / 1e9, dt / ((double)reps * R * nb) * 1e9);
    free(xq); free(x);
}

/* Routing exactly as the reference: softmax over the router, top-K, renormalized. */
static void route(const q4e_model *m, const q4e_layer *l, const float *x, int32_t *ids, float *wgt) {
    const uint32_t NE = m->c.n_expert, K = m->c.n_expert_used;
    double prob[512], mx = -1e300, sum = 0, wsum = 0;
    for (uint32_t e = 0; e < NE; e++) { prob[e] = dot_ref(&l->router, e, x); if (prob[e] > mx) mx = prob[e]; }
    for (uint32_t e = 0; e < NE; e++) { prob[e] = exp(prob[e] - mx); sum += prob[e]; }
    for (uint32_t i = 0; i < K; i++) {
        int best = -1;
        for (uint32_t e = 0; e < NE; e++) {
            int used = 0;
            for (uint32_t j = 0; j < i; j++) used |= ids[j] == (int32_t)e;
            if (!used && (best < 0 || prob[e] > prob[best])) best = (int)e;
        }
        ids[i] = best; wsum += prob[best];
    }
    for (uint32_t i = 0; i < K; i++) wgt[i] = (float)(prob[ids[i]] / wsum);
}

static void moe_ref(const q4e_moe_w *w, const float *x, const int32_t *ids, const float *wgt, int K, uint32_t E, uint32_t F, double *out) {
    float *h = q4e_malloc(F * sizeof(float));
    for (uint32_t d = 0; d < E; d++) out[d] = 0;
    for (int i = 0; i < K; i++) {
        for (uint32_t f = 0; f < F; f++) {
            const double g = dot_ref(&w->gate, (uint64_t)ids[i] * F + f, x), u = dot_ref(&w->up, (uint64_t)ids[i] * F + f, x);
            h[f] = q4e_silu((float)g) * (float)u;
        }
        for (uint32_t d = 0; d < E; d++) out[d] += wgt[i] * dot_ref(&w->down, (uint64_t)ids[i] * E + d, h);
    }
    free(h);
}

static q4e_moe_w layer_w(const q4e_layer *l) { q4e_moe_w w = { l->gate_exps, l->up_exps, l->down_exps }; return w; }

static void run_test(const q4e_model *m) {
    const q4e_config *c = &m->c;
    const uint32_t E = c->n_embd, F = c->n_ff_exp, K = c->n_expert_used;
    printf("kernel check (2000 random rows each, x ~ N(0,1)):\n");
    uint32_t seen[64]; int nseen = 0;
    for (uint32_t il = 0; il < c->n_trunk; il++) {
        const q4e_mat *ms[3] = { &m->layer[il].gate_exps, &m->layer[il].up_exps, &m->layer[il].down_exps };
        const char *nm[3] = { "gate_exps", "up_exps", "down_exps" };
        for (int k = 0; k < 3; k++) {
            uint32_t key = ms[k]->type * 4 + k; int dup = 0;
            for (int s = 0; s < nseen; s++) dup |= seen[s] == key;
            if (dup) continue;
            seen[nseen++] = key;
            char label[32]; snprintf(label, sizeof label, "L%u.%s", il, nm[k]);
            test_dots(ms[k], label);
        }
    }
    {   /* vector quantizer and fused silu */
        float g[512], u[512], h[512];
        q8k_block a[2], b[2];
        for (int i = 0; i < 512; i++) { g[i] = rndn() * 3; u[i] = rndn(); h[i] = q4e_silu(g[i]) * u[i]; }
        q8k_quantize(h, a, 512);
        q4e_silu_mul_quantize(g, u, b, 512);
        int qdiff = 0; double ddiff = 0;
        for (int k = 0; k < 2; k++) {
            ddiff = fmax(ddiff, fabs(a[k].d - b[k].d) / a[k].d);
            for (int i = 0; i < 256; i++) qdiff = qdiff > abs(a[k].qs[i] - b[k].qs[i]) ? qdiff : abs(a[k].qs[i] - b[k].qs[i]);
            for (int i = 0; i < 8; i++) qdiff = qdiff > abs(a[k].bsums[i] - b[k].bsums[i]) ? qdiff : abs(a[k].bsums[i] - b[k].bsums[i]);
        }
        q8k_quantize_avx(h, b, 512);
        int same = !memcmp(a, b, sizeof a);
        printf("q8k_quantize_avx identical to scalar: %s; fused silu+quantize: max |dq| %d, scale rel diff %.1e\n", same ? "yes" : "NO", qdiff, ddiff);
    }
    printf("kernel throughput, rows hot in cache, 1 thread:\n");
    kbench(&m->layer[0].gate_exps, "gate_exps");
    kbench(&m->layer[0].down_exps, "down_exps");
    printf("type mix over %u trunk layers:", c->n_trunk);
    for (int s = 0; s < nseen; s++) printf(" %s/%s", (const char *[]){ "gate", "up", "down" }[seen[s] % 4], gg_type_name(seen[s] / 4));
    printf("\n\nrouted MoE vs float reference (x ~ N(0,1), real routing):\n");
    q4e_pool *pool = q4e_pool_create(Q4E_CORES_P | Q4E_CORES_E, 0);
    q4e_moe_scratch *s = q4e_moe_scratch_new(E, F);
    float *x = q4e_malloc(E * sizeof(float)), *out = q4e_malloc(E * sizeof(float));
    double *ref = q4e_malloc(E * sizeof(double));
    const uint32_t layers[] = { 0, 1, 3, 10, 21, 38, 39 };
    double worst = 0;
    for (size_t t = 0; t < sizeof layers / sizeof *layers; t++) {
        const uint32_t il = layers[t];
        if (il >= c->n_trunk) continue;
        for (uint32_t d = 0; d < E; d++) x[d] = rndn();
        int32_t ids[16]; float wgt[16];
        route(m, &m->layer[il], x, ids, wgt);
        q4e_moe_w w = layer_w(&m->layer[il]);
        q4e_moe_routed(pool, s, &w, x, ids, wgt, (int)K, out);
        moe_ref(&w, x, ids, wgt, (int)K, E, F, ref);
        double num = 0, den = 0, mx = 0, cs = 0, na = 0;
        for (uint32_t d = 0; d < E; d++) {
            const double df = out[d] - ref[d];
            num += df * df; den += ref[d] * ref[d]; cs += out[d] * ref[d]; na += (double)out[d] * out[d];
            if (fabs(df) > mx) mx = fabs(df);
        }
        const double rel = sqrt(num / den);
        if (rel > worst) worst = rel;
        printf("  layer %2u experts", il);
        for (uint32_t i = 0; i < K; i++) printf(" %3d", ids[i]);
        printf("  rel L2 %.2e  cos %.7f  max|d| %.2e  |ref| %.3f\n", rel, cs / sqrt(den * na), mx, sqrt(den / E));
    }
    printf("worst rel L2 error: %.2e (int8 activations; float reference uses exact x and h)\n", worst);
    q4e_moe_scratch_free(s); q4e_pool_destroy(pool);
    free(x); free(out); free(ref);
}

/* ------------------------------------------------------------------ bench */

typedef struct {
    q4e_moe_w w[64];         /* per trunk layer, rows of the pooled experts */
    int32_t pool_ids[64][256];
    int pooled;              /* 1: w holds only pool experts (ids are pool slots) */
    uint64_t bytes_per_expert[64];
} bench_set;

static uint64_t expert_bytes(const q4e_moe_w *w, uint32_t E, uint32_t F) {
    return F * (w->gate.row_bytes + w->up.row_bytes) + (uint64_t)E * w->down.row_bytes;
}

#ifdef _WIN32
static int enable_lock_privilege(void) {
    HANDLE tok;
    if (!OpenProcessToken(GetCurrentProcess(), TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY, &tok)) return 0;
    TOKEN_PRIVILEGES tp = { 1 };
    if (!LookupPrivilegeValueA(NULL, "SeLockMemoryPrivilege", &tp.Privileges[0].Luid)) { CloseHandle(tok); return 0; }
    tp.Privileges[0].Attributes = SE_PRIVILEGE_ENABLED;
    AdjustTokenPrivileges(tok, FALSE, &tp, 0, NULL, NULL);
    const int ok = GetLastError() == ERROR_SUCCESS;
    CloseHandle(tok);
    return ok;
}

static uint8_t *alloc_locked(uint64_t n, const char **how) {
    if (enable_lock_privilege()) {
        const SIZE_T lp = GetLargePageMinimum();
        if (lp) {
            const uint64_t nn = (n + lp - 1) / lp * lp;
            uint8_t *p = VirtualAlloc(NULL, nn, MEM_RESERVE | MEM_COMMIT | MEM_LARGE_PAGES, PAGE_READWRITE);
            if (p) { *how = "large pages (2 MiB)"; return p; }
        }
    }
    uint8_t *p = VirtualAlloc(NULL, n, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (!p) q4e_die("VirtualAlloc failed");
    SIZE_T mn, mx;
    GetProcessWorkingSetSize(GetCurrentProcess(), &mn, &mx);
    SetProcessWorkingSetSize(GetCurrentProcess(), mn + n + (64u << 20), mx + n + (128u << 20));
    *how = VirtualLock(p, n) ? "4 KiB pages, VirtualLock" : "4 KiB pages (VirtualLock failed)";
    return p;
}
#else
static uint8_t *alloc_locked(uint64_t n, const char **how) { *how = "malloc"; return q4e_malloc(n); }
#endif

static void build_set(const q4e_model *m, bench_set *b, int P, int copy) {
    const q4e_config *c = &m->c;
    const uint32_t E = c->n_embd, F = c->n_ff_exp;
    uint64_t total = 0;
    for (uint32_t il = 0; il < c->n_trunk; il++) {
        b->w[il] = layer_w(&m->layer[il]);
        b->bytes_per_expert[il] = expert_bytes(&b->w[il], E, F);
        /* distinct random experts */
        int32_t perm[256];
        for (int e = 0; e < (int)c->n_expert; e++) perm[e] = e;
        for (int i = 0; i < P; i++) { int k = i + (int)(rnd() % (c->n_expert - i)); int32_t t = perm[i]; perm[i] = perm[k]; perm[k] = t; b->pool_ids[il][i] = perm[i]; }
        total += b->bytes_per_expert[il] * P;
    }
    b->pooled = copy;
    if (copy) {
        const char *how;
        uint8_t *buf = alloc_locked(total, &how), *dst = buf;
        for (uint32_t il = 0; il < c->n_trunk; il++) {
            q4e_moe_w src = b->w[il], *w = &b->w[il];
            q4e_mat *mats[3] = { &w->gate, &w->up, &w->down };
            const q4e_mat *srcs[3] = { &src.gate, &src.up, &src.down };
            const uint32_t rows_per[3] = { F, F, E };
            for (int k = 0; k < 3; k++) {
                const uint64_t sz = (uint64_t)rows_per[k] * srcs[k]->row_bytes;
                mats[k]->data = dst;
                mats[k]->nrows = (uint64_t)rows_per[k] * P;
                for (int i = 0; i < P; i++, dst += sz) memcpy(dst, srcs[k]->data + (uint64_t)b->pool_ids[il][i] * sz, sz);
            }
        }
        printf("pool copied to private buffer: %.2f GB, %s\n", total / 1e9, how);
    } else {
        /* pre-touch the pool in the mapped file */
        volatile uint8_t sink = 0;
        for (uint32_t il = 0; il < c->n_trunk; il++)
            for (int i = 0; i < P; i++) {
                const q4e_moe_w *w = &b->w[il];
                const uint64_t e = (uint64_t)b->pool_ids[il][i];
                for (uint64_t o = 0; o < F * w->gate.row_bytes; o += 4096) sink ^= w->gate.data[e * F * w->gate.row_bytes + o];
                for (uint64_t o = 0; o < F * w->up.row_bytes; o += 4096) sink ^= w->up.data[e * F * w->up.row_bytes + o];
                for (uint64_t o = 0; o < (uint64_t)E * w->down.row_bytes; o += 4096) sink ^= w->down.data[e * E * w->down.row_bytes + o];
            }
        (void)sink;
        printf("pool resident in the mapped GGUF: %.2f GB (pre-touched)\n", total / 1e9);
    }
}

/* Plain streaming read of the same expert bytes: the in-process bandwidth ceiling. */
typedef struct { q4e_pool *pool; const bench_set *b; const int32_t *ids; int K; uint32_t E, F, il; __m256i *sink; } read_job;

static void read_worker(void *arg, int tid, int nth) {
    read_job *j = arg;
    const q4e_moe_w *w = &j->b->w[j->il];
    const uint64_t sz[3] = { j->F * w->gate.row_bytes, j->F * w->up.row_bytes, (uint64_t)j->E * w->down.row_bytes };
    const uint8_t *base[3] = { w->gate.data, w->up.data, w->down.data };
    const uint64_t CH = 16384;
    const uint64_t nk[3] = { (sz[0] + CH - 1) / CH, (sz[1] + CH - 1) / CH, (sz[2] + CH - 1) / CH };
    const uint64_t per_e = nk[0] + nk[1] + nk[2];
    __m256i acc = _mm256_setzero_si256();
    (void)nth;
    for (;;) {
        const int64_t c0 = q4e_pool_next(j->pool, 0, 1);
        if (c0 >= (int64_t)(per_e * j->K)) break;
        const int i = (int)(c0 / per_e);
        uint64_t ck = (uint64_t)(c0 % per_e);
        int k = 0;
        while (ck >= nk[k]) ck -= nk[k++];
        const uint64_t off = ck * CH;
        const uint8_t *p = base[k] + (uint64_t)j->ids[i] * sz[k] + off;
        const uint64_t n = sz[k] - off < CH ? sz[k] - off : CH;
        for (uint64_t o = 0; o + 128 <= n; o += 128) {
            acc = _mm256_xor_si256(acc, _mm256_loadu_si256((const __m256i *)(p + o)));
            acc = _mm256_xor_si256(acc, _mm256_loadu_si256((const __m256i *)(p + o + 32)));
            acc = _mm256_xor_si256(acc, _mm256_loadu_si256((const __m256i *)(p + o + 64)));
            acc = _mm256_xor_si256(acc, _mm256_loadu_si256((const __m256i *)(p + o + 96)));
        }
    }
    j->sink[tid * 2] = _mm256_xor_si256(j->sink[tid * 2], acc);
}

/* Aggregate cache-hot compute: every worker loops over its own 128 rows. */
typedef struct { const q4e_mat *m; q8k_block *xq; int reps; double *t; uint64_t row0[64]; } kpar_job;
static void kpar_worker(void *arg, int tid, int nth) {
    kpar_job *j = arg;
    const uint64_t nb = j->m->ncols / 256;
    q4e_dot_fn f = q4e_dot_for(j->m->type);
    volatile float sink = 0;
    const double t0 = now_s();
    for (int k = 0; k < j->reps; k++)
        for (uint64_t r = 0; r < 128; r++) sink += f(j->m->data + (j->row0[tid] + r) * j->m->row_bytes, j->xq, nb);
    j->t[tid] = now_s() - t0;
    (void)nth;
}

static void kpar(const q4e_mat *m, unsigned mask, int nthreads) {
    q4e_pool *pool = q4e_pool_create(mask, nthreads);
    const int n = q4e_pool_size(pool);
    const uint64_t nb = m->ncols / 256;
    float *x = q4e_malloc(m->ncols * sizeof(float));
    for (uint64_t i = 0; i < m->ncols; i++) x[i] = rndn();
    kpar_job j = { m, q4e_malloc(nb * sizeof(q8k_block)), 3000, q4e_calloc(64, sizeof(double)) };
    q8k_quantize(x, j.xq, m->ncols);
    q4e_prepare_x(q4e_x_layout(m->type), j.xq, nb);
    for (int t = 0; t < n; t++) j.row0[t] = (uint64_t)t * 128;
    q4e_pool_run(pool, kpar_worker, &j);
    double tot = 0, mx = 0;
    for (int t = 0; t < n; t++) { tot += 3000.0 * 128 * m->row_bytes / j.t[t]; if (j.t[t] > mx) mx = j.t[t]; }
    printf("  %-7s threads %2d (cpus", gg_type_name(m->type), n);
    for (int t = 0; t < n; t++) printf(" %d", q4e_pool_cpu(pool, t));
    printf("): aggregate %.1f GB/s, per-thread", tot / 1e9);
    for (int t = 0; t < n; t++) printf(" %.1f", 3000.0 * 128 * m->row_bytes / j.t[t] / 1e9);
    printf("\n");
    free(x); free(j.xq); free(j.t);
    q4e_pool_destroy(pool);
}

extern double q4e_moe_prof[4];
static int cmp_d(const void *a, const void *b) { const double x = *(const double *)a, y = *(const double *)b; return x < y ? -1 : x > y; }

static void bench_one(const q4e_model *m, const bench_set *b, int P, unsigned mask, int nthreads, int T) {
    const q4e_config *c = &m->c;
    const uint32_t E = c->n_embd, F = c->n_ff_exp, K = c->n_expert_used, L = c->n_trunk;
    q4e_pool *pool = q4e_pool_create(mask, nthreads);
    q4e_moe_scratch *s = q4e_moe_scratch_new(E, F);
    float *x = q4e_malloc(E * sizeof(float)), *out = q4e_malloc(E * sizeof(float));
    double *tm = q4e_malloc(T * sizeof(double)), *tr = q4e_malloc(T * sizeof(double));
    __m256i *sink = _mm_malloc(sizeof(__m256i) * 2 * 64, 64);
    memset(sink, 0, sizeof(__m256i) * 2 * 64);
    for (uint32_t d = 0; d < E; d++) x[d] = rndn();
    uint64_t bytes = 0;
    for (uint32_t il = 0; il < L; il++) bytes += b->bytes_per_expert[il] * K;
    const float wgt[16] = { .2f, .15f, .15f, .1f, .1f, .1f, .1f, .1f };
    for (int t = -10; t < T; t++) {
        if (t == 0) memset(q4e_moe_prof, 0, sizeof(double) * 4);
        int32_t ids[64][16];
        for (uint32_t il = 0; il < L; il++)
            for (uint32_t i = 0; i < K; i++) {
                int slot, dup;
                do { slot = (int)(rnd() % P); dup = 0; for (uint32_t j = 0; j < i; j++) dup |= ids[il][j] == (b->pooled ? slot : b->pool_ids[il][slot]); } while (dup);
                ids[il][i] = b->pooled ? slot : b->pool_ids[il][slot];
            }
        double t0 = now_s();
        for (uint32_t il = 0; il < L; il++) q4e_moe_routed(pool, s, &b->w[il], x, ids[il], wgt, (int)K, out);
        double t1 = now_s();
        for (uint32_t il = 0; il < L; il++) {
            read_job rj = { pool, b, ids[il], (int)K, E, F, il, sink };
            q4e_pool_reset_counters(pool);
            q4e_pool_run(pool, read_worker, &rj);
        }
        double t2 = now_s();
        if (t >= 0) { tm[t] = t1 - t0; tr[t] = t2 - t1; }
    }
    qsort(tm, T, sizeof(double), cmp_d);
    qsort(tr, T, sizeof(double), cmp_d);
    const double med = tm[T / 2], p10 = tm[T / 10], p90 = tm[T * 9 / 10], rmed = tr[T / 2];
    printf("  threads %2d  moe median %6.2f ms (p10 %6.2f, p90 %6.2f)  %5.1f GB/s | plain read %6.2f ms %5.1f GB/s | kernel/read %.2f\n",
           q4e_pool_size(pool), med * 1e3, p10 * 1e3, p90 * 1e3, bytes / med / 1e9, rmed * 1e3, bytes / rmed / 1e9, med / rmed);
    fflush(stdout);
    _mm_free(sink);
    free(tm); free(tr); free(x); free(out);
    q4e_moe_scratch_free(s);
    q4e_pool_destroy(pool);
}

int main(int argc, char **argv) {
    const char *model = NULL, *threads = NULL, *cores = "pe";
    int test = 0, bench = 0, kp = 0, P = 24, copy = 0, T = 200;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-m") && i + 1 < argc) model = argv[++i];
        else if (!strcmp(argv[i], "--test")) test = 1;
        else if (!strcmp(argv[i], "--bench")) bench = 1;
        else if (!strcmp(argv[i], "--pool") && i + 1 < argc) P = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) threads = argv[++i];
        else if (!strcmp(argv[i], "--cores") && i + 1 < argc) cores = argv[++i];
        else if (!strcmp(argv[i], "--copy")) copy = 1;
        else if (!strcmp(argv[i], "--kpar")) kp = 1;
        else if (!strcmp(argv[i], "--tokens") && i + 1 < argc) T = atoi(argv[++i]);
        else { fprintf(stderr, "usage: q4moe -m MODEL [--test] [--bench --pool N --threads a,b --cores p|pe|pes|all --copy --tokens T]\n"); return 2; }
    }
    if (!model || (!test && !bench && !kp)) { fprintf(stderr, "need -m MODEL and --test and/or --bench\n"); return 2; }
    q4e_cpu_topology topo;
    q4e_cpu_topology_get(&topo);
    printf("cpu: %d P cores (%d with SMT), %d E cores in L3, %d LP-E cores\n", topo.n_p, topo.n_p_smt, topo.n_e, topo.n_lpe);
    q4e_model m;
    q4e_model_load(&m, model);
    if (test) run_test(&m);
    if (kp) {
        const int ns[] = { 1, 6, 10, 14 };
        for (int i = 0; i < 4; i++) kpar(&m.layer[0].gate_exps, Q4E_CORES_P | Q4E_CORES_E, ns[i]);
        kpar(&m.layer[0].gate_exps, Q4E_CORES_E, 8);
        kpar(&m.layer[0].down_exps, Q4E_CORES_P | Q4E_CORES_E, 14);
    }
    if (bench) {
        unsigned mask = Q4E_CORES_P | Q4E_CORES_E;
        if (!strcmp(cores, "p")) mask = Q4E_CORES_P;
        else if (!strcmp(cores, "pes")) mask = Q4E_CORES_P | Q4E_CORES_E | Q4E_CORES_P_SMT;
        else if (!strcmp(cores, "all")) mask = Q4E_CORES_P | Q4E_CORES_E | Q4E_CORES_P_SMT | Q4E_CORES_LPE;
        if (P < (int)m.c.n_expert_used || P > (int)m.c.n_expert) q4e_die("bad --pool");
        static bench_set b;
        build_set(&m, &b, P, copy);
        uint64_t bytes = 0;
        for (uint32_t il = 0; il < m.c.n_trunk; il++) bytes += b.bytes_per_expert[il] * m.c.n_expert_used;
        printf("per token: %u layers x %u experts = %.1f MB of expert weights; cores=%s\n", m.c.n_trunk, m.c.n_expert_used, bytes / 1e6, cores);
        if (!threads) bench_one(&m, &b, P, mask, 0, T);
        else {
            char buf[256]; snprintf(buf, sizeof buf, "%s", threads);
            for (char *tok = strtok(buf, ","); tok; tok = strtok(NULL, ",")) bench_one(&m, &b, P, mask, atoi(tok), T);
        }
    }
    q4e_model_free(&m);
    return 0;
}
