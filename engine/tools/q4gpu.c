/* M3 check: GPU trunk (step mode) against the CPU reference, half layer by half layer.
 *
 *   q4gpu -m MODEL --tokens a,b,c [--fast] [--cap N]
 *
 * Routed experts for the GPU path are computed on the CPU: exactly like the reference
 * (float dequantization, double sums) by default, or with the M2 int8 kernels (--fast).
 * For every position it prints the worst relative L2 error of the residual streams over
 * the 80 half layers, the first half layer above 1e-3, and the agreement of the logits. */
#include "../src/cpu_kernels.h"
#include "../src/cpu_moe.h"
#include "../src/gpu.h"
#include "../src/model.h"
#include "../src/quant.h"
#include "../src/ref.h"
#include "../src/threads.h"
#include "../src/util.h"
#include <float.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
static double now_s(void) { LARGE_INTEGER f, c; QueryPerformanceFrequency(&f); QueryPerformanceCounter(&c); return (double)c.QuadPart / f.QuadPart; }
#endif

typedef struct { float *snap; uint32_t hd; } hook_ctx;
static void hook(uint32_t step, const float *R, void *ctx) {
    hook_ctx *h = ctx;
    memcpy(h->snap + (size_t)step * h->hd, R, h->hd * sizeof(float));
}

static void routed_exact(const q4e_model *m, uint32_t il, const float *x, const int32_t *ids, const float *w, float *out) {
    const q4e_config *c = &m->c;
    const q4e_layer *l = &m->layer[il];
    const uint32_t E = c->n_embd, F = c->n_ff_exp, K = c->n_expert_used;
    double *acc = q4e_calloc(E, sizeof(double));
    float *h = q4e_malloc((size_t)K * F * sizeof(float));
    int32_t r;
#pragma omp parallel for schedule(static)
    for (r = 0; r < (int32_t)(K * F); r++) {
        const uint32_t i = (uint32_t)r / F, f = (uint32_t)r % F;
        float row[8192];
        double g = 0, u = 0;
        q4e_dequant_row(l->gate_exps.type, l->gate_exps.data + ((uint64_t)ids[i] * F + f) * l->gate_exps.row_bytes, row, E);
        for (uint32_t d = 0; d < E; d++) g += (double)row[d] * x[d];
        q4e_dequant_row(l->up_exps.type, l->up_exps.data + ((uint64_t)ids[i] * F + f) * l->up_exps.row_bytes, row, E);
        for (uint32_t d = 0; d < E; d++) u += (double)row[d] * x[d];
        h[r] = q4e_silu((float)g) * (float)u;
    }
    int32_t dd;
#pragma omp parallel for schedule(static)
    for (dd = 0; dd < (int32_t)E; dd++) {
        float row[8192];
        double a = 0;
        for (uint32_t i = 0; i < K; i++) {
            q4e_dequant_row(l->down_exps.type, l->down_exps.data + ((uint64_t)ids[i] * E + (uint32_t)dd) * l->down_exps.row_bytes, row, F);
            double y = 0;
            for (uint32_t f = 0; f < F; f++) y += (double)row[f] * h[i * F + f];
            a += (float)w[i] * (float)y;
        }
        acc[dd] = a;
    }
    for (uint32_t d = 0; d < E; d++) out[d] = (float)acc[d];
    free(h); free(acc);
}

static double rel_err(const float *a, const float *b, uint64_t n) {
    double num = 0, den = 0;
    for (uint64_t i = 0; i < n; i++) { const double d = (double)a[i] - b[i]; num += d * d; den += (double)b[i] * b[i]; }
    return sqrt(num / (den > 0 ? den : 1));
}

int main(int argc, char **argv) {
    const char *model = NULL, *toks = NULL;
    int fast = 0, profile = 0;
    uint32_t cap = 4096, topk = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-m") && i + 1 < argc) model = argv[++i];
        else if (!strcmp(argv[i], "--tokens") && i + 1 < argc) toks = argv[++i];
        else if (!strcmp(argv[i], "--fast")) fast = 1;
        else if (!strcmp(argv[i], "--profile")) profile = 1;
        else if (!strcmp(argv[i], "--bench-mv")) profile = 2;
        else if (!strcmp(argv[i], "--test-mvb")) profile = 3;
        else if (!strcmp(argv[i], "--topk") && i + 1 < argc) topk = (uint32_t)atoi(argv[++i]);
        else if (!strcmp(argv[i], "--cap") && i + 1 < argc) cap = (uint32_t)atoi(argv[++i]);
        else { fprintf(stderr, "usage: q4gpu -m MODEL --tokens a,b,c [--fast] [--cap N]\n"); return 2; }
    }
    if (!model || !toks) { fprintf(stderr, "need -m and --tokens\n"); return 2; }
    int32_t tk[4096]; int nt = 0;
    { char *b = _strdup(toks); for (char *t = strtok(b, ","); t && nt < 4096; t = strtok(NULL, ",")) tk[nt++] = atoi(t); free(b); }

    q4e_model m;
    q4e_model_load(&m, model);
    if (topk) m.c.idx_top_k = topk;   /* test the block-selection path on short sequences */
    const q4e_config *c = &m.c;
    const uint32_t E = c->n_embd, HD = E * c->n_hc, L = c->n_trunk;
    double t0 = now_s();
    q4e_gpu *g = q4e_gpu_new(&m, cap);
    printf("gpu: trunk uploaded in %.1f s, %.2f GB of VRAM\n", now_s() - t0, q4e_gpu_vram_bytes(g) / 1e9);
    if (profile == 2) { q4e_gpu_bench_mv(g); q4e_gpu_bench_mv(g); return 0; }
    if (profile == 3) { q4e_gpu_test_mvb(g); return 0; }
    if (profile) {
        for (int p = 0; p < nt; p++) q4e_gpu_profile_token(g, tk[p], (uint32_t)p);
        return 0;
    }
    q4e_ref_state st;
    q4e_ref_init(&st, &m, cap);
    hook_ctx hc = { q4e_malloc((size_t)2 * L * HD * sizeof(float)), HD };
    q4e_ref_hook = hook;
    q4e_ref_hook_ctx = &hc;
    float *Rg = q4e_malloc(HD * sizeof(float));
    float *lr = q4e_malloc(c->n_vocab * sizeof(float)), *lg = q4e_malloc(c->n_vocab * sizeof(float));
    float *x = q4e_malloc(E * sizeof(float)), *y = q4e_malloc(E * sizeof(float)), *emb = q4e_malloc(E * sizeof(float));
    int32_t prev[4] = { c->ple_eos_id, c->ple_eos_id, c->ple_eos_id, c->ple_eos_id };
    q4e_pool *pool = fast ? q4e_pool_create(Q4E_CORES_P | Q4E_CORES_E, 0) : NULL;
    q4e_moe_scratch *ms = fast ? q4e_moe_scratch_new(E, c->n_ff_exp) : NULL;
    int agree = 0;
    double sum_kl = 0;
    for (int p = 0; p < nt; p++) {
        q4e_ref_forward(&m, &st, tk[p], (uint32_t)p, lr);
        uint64_t rows[Q4E_MAX_PLE_HEADS];
        q4e_ple_rows(c, tk[p], prev, rows);
        for (uint32_t h = 0; h < c->ple_heads; h++)
            q4e_dequant_row(m.ngram.type, m.ngram.data + rows[h] * m.ngram.row_bytes, emb + (size_t)h * c->ple_head_dim, c->ple_head_dim);
        q4e_gpu_token_begin(g, tk[p], (uint32_t)p, emb);
        double worst = 0; int first_bad = -1, route_diff = 0;
        for (uint32_t il = 0; il < L; il++) {
            int32_t ids[16]; float w[16];
            q4e_gpu_layer_pre(g, il, x, ids, w);
            q4e_gpu_get_residual(g, Rg);
            double e = rel_err(Rg, hc.snap + (size_t)(2 * il) * HD, HD);
            if (e > worst) worst = e;
            if (e > 1e-3 && first_bad < 0) first_bad = (int)(2 * il);
            if (fast) {
                q4e_moe_w mw = { m.layer[il].gate_exps, m.layer[il].up_exps, m.layer[il].down_exps };
                q4e_moe_routed(pool, ms, &mw, x, ids, w, (int)c->n_expert_used, y);
            } else routed_exact(&m, il, x, ids, w, y);
            q4e_gpu_layer_post(g, il, y);
            q4e_gpu_get_residual(g, Rg);
            e = rel_err(Rg, hc.snap + (size_t)(2 * il + 1) * HD, HD);
            if (e > worst) worst = e;
            if (e > 1e-3 && first_bad < 0) first_bad = (int)(2 * il + 1);
            (void)route_diff;
        }
        const int32_t top_g = q4e_gpu_token_end(g, lg);
        int32_t top_r = 0;
        for (uint32_t v = 1; v < c->n_vocab; v++) if (lr[v] > lr[top_r]) top_r = (int32_t)v;
        /* KL(ref || gpu) over the full vocabulary */
        double mr = -DBL_MAX, mg = -DBL_MAX, sr = 0, sg = 0, kl = 0, maxd = 0;
        for (uint32_t v = 0; v < c->n_vocab; v++) { if (lr[v] > mr) mr = lr[v]; if (lg[v] > mg) mg = lg[v]; }
        for (uint32_t v = 0; v < c->n_vocab; v++) { sr += exp(lr[v] - mr); sg += exp(lg[v] - mg); }
        for (uint32_t v = 0; v < c->n_vocab; v++) {
            const double a = lr[v] - mr - log(sr), b = lg[v] - mg - log(sg);
            kl += exp(a) * (a - b);
            if (fabs(lr[v] - lg[v]) > maxd) maxd = fabs(lr[v] - lg[v]);
        }
        agree += top_g == top_r;
        sum_kl += kl;
        printf("pos %3d tok %6d | residual worst rel err %.2e | top1 ref %6d gpu %6d%s | max|dlogit| %.3f KL %.2e\n",
               p, tk[p], worst, top_r, top_g, top_g == top_r ? "" : "  <-- differs", maxd, kl);
        if (first_bad >= 0) printf("        first half layer above 1e-3: %d\n", first_bad);
        fflush(stdout);
    }
    printf("top-1 agreement %d/%d, mean KL %.2e (%s experts)\n", agree, nt, sum_kl / nt, fast ? "int8 CPU" : "exact float");
    q4e_gpu_free(g);
    return 0;
}
