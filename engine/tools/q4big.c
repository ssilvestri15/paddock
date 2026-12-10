/* Grouped CPU MoE for long prompts against the per-token path (8 tokens per call):
 *   q4big -m MODEL [--tokens N] [--layers L]
 * N tokens with random x and random routing (8 distinct experts each) per layer, for L different layers (each
 * layer's experts are new to the caches); prints time per layer and the largest difference between the two. */
#include "../src/cpu_kernels.h"
#include "../src/cpu_moe.h"
#include "../src/model.h"
#include "../src/threads.h"
#include "../src/util.h"
#include <math.h>
#include <immintrin.h>
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

static double now_s(void) {
    static LARGE_INTEGER f; LARGE_INTEGER c;
    if (!f.QuadPart) QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart / (double)f.QuadPart;
}
static uint64_t rng = 0x9E3779B97F4A7C15ull;
static uint64_t rnd(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; }
static float rndn(void) { float s = 0; for (int i = 0; i < 12; i++) s += (float)(rnd() >> 40) / (float)(1ull << 24); return s - 6.0f; }

int main(int argc, char **argv) {
    const char *model = NULL; int N = 128, NL = 6;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-m") && i + 1 < argc) model = argv[++i];
        else if (!strcmp(argv[i], "--tokens") && i + 1 < argc) N = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--layers") && i + 1 < argc) NL = atoi(argv[++i]);
    }
    if (!model) { fprintf(stderr, "usage: q4big -m MODEL [--tokens N] [--layers L]\n"); return 2; }
    q4e_model m; q4e_model_load(&m, model);
    const q4e_config *c = &m.c;
    const uint32_t E = c->n_embd, F = c->n_ff_exp, K = c->n_expert_used, NE = c->n_expert;
    q4e_pool *pool = q4e_pool_create(Q4E_CORES_P | Q4E_CORES_E, 0);
    q4e_moe_scratch *s = q4e_moe_scratch_new(E, F);
    q4e_moe_big *big = q4e_moe_big_new(E, F, (uint32_t)N, K);
    float *x = _mm_malloc((size_t)N * E * 4, 64), *y1 = _mm_malloc((size_t)N * E * 4, 64), *y2 = _mm_malloc((size_t)N * E * 4, 64);
    int32_t *ids = malloc((size_t)N * K * 4); float *wg = malloc((size_t)N * K * 4);
    {   /* fault in the expert pages of the layers used, as the engine does at load */
        volatile uint64_t sum = 0;
        for (int L = 0; L < NL; L++)
            for (uint32_t il = (uint32_t)(L * 2) % c->n_trunk, q = 0; q < 2; q++, il = (il + 1) % c->n_trunk) {
                const q4e_mat *ms[3] = { &m.layer[il].gate_exps, &m.layer[il].up_exps, &m.layer[il].down_exps };
                for (int k = 0; k < 3; k++) for (uint64_t o = 0; o < ms[k]->nrows * ms[k]->row_bytes; o += 4096) sum += ms[k]->data[o];
            }
    }
    double t_old = 0, t_new = 0, worst = 0;
    for (int L = 0; L < NL; L++) {
        const uint32_t ila = (uint32_t)(L * 2) % c->n_trunk, ilb = (ila + 1) % c->n_trunk;
        for (size_t i = 0; i < (size_t)N * E; i++) x[i] = rndn();
        for (int t = 0; t < N; t++) {
            float ws = 0;
            for (uint32_t k = 0; k < K; k++) {
                int32_t id; int dup;
                do { id = (int32_t)(rnd() % NE); dup = 0; for (uint32_t q = 0; q < k; q++) dup |= ids[t * K + q] == id; } while (dup);
                ids[t * K + k] = id; wg[t * K + k] = 0.5f + (float)(rnd() % 1000) / 1000.0f; ws += wg[t * K + k];
            }
            for (uint32_t k = 0; k < K; k++) wg[t * K + k] /= ws;
        }
        q4e_moe_w wa = { m.layer[ila].gate_exps, m.layer[ila].up_exps, m.layer[ila].down_exps };
        q4e_moe_w wb = { m.layer[ilb].gate_exps, m.layer[ilb].up_exps, m.layer[ilb].down_exps };
        /* old path on layer a, new path on layer b (both cold), then the new path on layer a for the check */
        double t0 = now_s();
        for (int t = 0; t < N; t += 8) {
            const float *xs[8]; float *ys[8]; const int32_t *ip[8]; const float *wp[8]; int kc[8];
            const int nt = N - t < 8 ? N - t : 8;
            for (int b = 0; b < nt; b++) { xs[b] = x + (size_t)(t + b) * E; ys[b] = y1 + (size_t)(t + b) * E; ip[b] = ids + (t + b) * K; wp[b] = wg + (t + b) * K; kc[b] = (int)K; }
            q4e_moe_routed_multi(pool, s, &wa, nt, xs, ip, wp, kc, ys);
        }
        t_old += now_s() - t0;
        t0 = now_s();
        q4e_moe_grouped(pool, big, &wb, N, x, E, ids, wg, (int)K, y2, E);
        t_new += now_s() - t0;
        q4e_moe_grouped(pool, big, &wa, N, x, E, ids, wg, (int)K, y2, E);
        double num = 0, den = 0;
        for (size_t i = 0; i < (size_t)N * E; i++) { const double d = (double)y1[i] - y2[i]; num += d * d; den += (double)y1[i] * y1[i]; }
        const double rel = sqrt(num / (den > 0 ? den : 1));
        if (rel > worst) worst = rel;
    }
    printf("%d token, %d strati: per token (8 per chiamata) %.1f ms/strato, raggruppato %.1f ms/strato (%.1fx), scarto relativo max %.1e\n",
           N, NL, 1e3 * t_old / NL, 1e3 * t_new / NL, t_old / t_new, worst);
    return 0;
}
