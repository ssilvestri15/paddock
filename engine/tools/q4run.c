/* Runs the hybrid engine on token ids.
 *
 *   q4run -m MODEL (--tokens a,b | --tokens-file F) [--top N] [--dump F]   same output as q4ref
 *   q4run -m MODEL --tokens a,b --gen N [--temp T --top-k K --top-p P --seed S]   generation speed
 *   other: --ctx N, --threads N, --ngram-mmap, --repeat R (repeat the generation R times)
 */
#include "../src/engine.h"
#include "../src/ngram.h"
#include "../src/util.h"
#include <float.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
static double now_s(void) { LARGE_INTEGER f, c; QueryPerformanceFrequency(&f); QueryPerformanceCounter(&c); return (double)c.QuadPart / (double)f.QuadPart; }
#endif

static int read_tokens(const char *s, int32_t *t, int max) {
    int n = 0;
    char *b = _strdup(s);
    for (char *p = strtok(b, ", \r\n\t"); p && n < max; p = strtok(NULL, ", \r\n\t")) t[n++] = atoi(p);
    free(b);
    return n;
}

int main(int argc, char **argv) {
    const char *model = NULL, *dump = NULL;
    static int32_t toks[65536];
    int nt = 0, top = 0, gen = 0, repeat = 1;
    q4e_engine_opts o = { 8192, 0, 1u << 20, 0, 1, NULL, 0, 0, 0 };
    q4e_sampling smp = { 0.0f, 1.0f, 0, 1234 };
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-m") && i + 1 < argc) model = argv[++i];
        else if (!strcmp(argv[i], "--tokens") && i + 1 < argc) nt = read_tokens(argv[++i], toks, 65536);
        else if (!strcmp(argv[i], "--tokens-file") && i + 1 < argc) {
            FILE *f = fopen(argv[++i], "rb");
            if (!f) q4e_die("cannot read tokens file");
            static char buf[1 << 20];
            const size_t r = fread(buf, 1, sizeof buf - 1, f); buf[r] = 0; fclose(f);
            nt = read_tokens(buf, toks, 65536);
        }
        else if (!strcmp(argv[i], "--top") && i + 1 < argc) top = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--dump") && i + 1 < argc) dump = argv[++i];
        else if (!strcmp(argv[i], "--gen") && i + 1 < argc) gen = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--repeat") && i + 1 < argc) repeat = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--temp") && i + 1 < argc) smp.temperature = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--top-k") && i + 1 < argc) smp.top_k = (uint32_t)atoi(argv[++i]);
        else if (!strcmp(argv[i], "--top-p") && i + 1 < argc) smp.top_p = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) smp.seed = (uint32_t)atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ctx") && i + 1 < argc) o.ctx = (uint32_t)atoi(argv[++i]);
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) o.threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ngram-mmap")) o.ngram_mmap = 1;
        else if (!strcmp(argv[i], "--expert-stats") && i + 1 < argc) o.expert_stats = argv[++i];
        else if (!strcmp(argv[i], "--no-expert-cache")) o.expert_cache = -1;
        else if (!strcmp(argv[i], "--warm")) o.warm = 1;
        else if (!strcmp(argv[i], "--vram-reserve") && i + 1 < argc) o.vram_reserve_mb = (uint32_t)atoi(argv[++i]);
        else { fprintf(stderr, "q4run: unknown argument %s\n", argv[i]); return 2; }
    }
    if (!model || nt == 0) { fprintf(stderr, "usage: q4run -m MODEL --tokens a,b,... [--top N] [--dump F] [--gen N]\n"); return 2; }
    q4e_engine *e = q4e_engine_new(model, &o);
    const q4e_model *m = q4e_engine_model(e);
    const uint32_t V = m->c.n_vocab;
    if (!gen) {
        float *logits = q4e_malloc((size_t)V * sizeof(float));
        FILE *df = dump ? fopen(dump, "wb") : NULL;
        for (int p = 0; p < nt; p++) {
            const double t0 = now_s();
            q4e_engine_step(e, toks[p], &smp, logits, NULL);
            const double dt = now_s() - t0;
            if (df && fwrite(logits, sizeof(float), V, df) != V) q4e_die("dump write failed");
            double mx = -DBL_MAX, se = 0;
            for (uint32_t v = 0; v < V; v++) if (logits[v] > mx) mx = logits[v];
            for (uint32_t v = 0; v < V; v++) se += exp(logits[v] - mx);
            const double lse = mx + log(se);
            int best[64]; const int k = top > 64 ? 64 : top;
            for (int a = 0; a < k; a++) {
                int bi = -1;
                for (uint32_t v = 0; v < V; v++) {
                    int used = 0; for (int b = 0; b < a; b++) used |= best[b] == (int)v;
                    if (!used && (bi < 0 || logits[v] > logits[bi])) bi = (int)v;
                }
                best[a] = bi;
            }
            printf("{\"pos\":%d,\"token\":%d,\"sec\":%.4f,", p, toks[p], dt);
            if (p + 1 < nt) printf("\"lp_next\":%.6f,", logits[toks[p + 1]] - lse);
            printf("\"top\":[");
            for (int a = 0; a < k; a++) printf("%s[%d,%.6f]", a ? "," : "", best[a], logits[best[a]] - lse);
            printf("]}\n");
        }
        if (df) fclose(df);
    } else {
        for (int r = 0; r < repeat; r++) {
            q4e_engine_reset(e);
            q4e_engine_stats_reset(e);
            const int e_nvocab = (int)q4e_engine_model(e)->c.n_vocab;
            const double t0 = now_s();
            int32_t next = 0;
            if (nt > 1) q4e_engine_feed(e, toks, (uint32_t)(nt - 1));
            float *lg = getenv("Q4E_TOPLOG") ? (float *)malloc(e_nvocab * sizeof(float)) : NULL;
            next = q4e_engine_step(e, toks[nt - 1], &smp, lg, NULL);
            if (lg) {
                for (int a = 0; a < 5; a++) { int bi = 0; for (int v = 1; v < e_nvocab; v++) if (lg[v] > lg[bi]) bi = v; printf("top%d %d %.4f  ", a, bi, lg[bi]); lg[bi] = -1e30f; }
                printf("\n");
                free(lg);
            }
            const double t1 = now_s();
            q4e_engine_stats st0; q4e_engine_stats_get(e, &st0);
            printf("prompt %d tokens: %.2f s (%.1f tok/s) | CPU experts %.2f s, waiting for GPU %.2f s, n-gram %.2f s, VRAM hits %.1f%%\n", nt, t1 - t0, nt / (t1 - t0), st0.expert_s, st0.wait_gpu_s, st0.ngram_s, st0.experts ? 100.0 * st0.experts_gpu / st0.experts : 0.0);
            printf("gen:");
            int produced = 0;
            if (q4e_engine_mtp(e) && !getenv("Q4E_NO_SPEC")) {
                while (produced < gen) {
                    int32_t o2[2];
                    printf(" %d", next); produced++;
                    const int k = q4e_engine_step_spec(e, next, &smp, o2, NULL);
                    for (int a = 0; a + 1 < k && produced < gen; a++) { printf(" %d", o2[a]); produced++; }
                    next = o2[k - 1];
                }
            } else
                for (int g = 0; g < gen; g++) { printf(" %d", next); next = q4e_engine_step(e, next, &smp, NULL, NULL); }
            const double t2 = now_s();
            q4e_engine_stats st; q4e_engine_stats_get(e, &st);
            const double n = (double)(st.tokens - st0.tokens);
            printf("\ngenerate %d tokens: %.2f s = %.2f tok/s | per token: total %.2f ms, CPU experts %.2f ms, waiting for GPU %.2f ms, n-gram %.3f ms | VRAM expert hits %.1f%%\n",
                   gen, t2 - t1, gen / (t2 - t1), (st.total_s - st0.total_s) / n * 1e3, (st.expert_s - st0.expert_s) / n * 1e3,
                   (st.wait_gpu_s - st0.wait_gpu_s) / n * 1e3, (st.ngram_s - st0.ngram_s) / n * 1e3,
                   st.experts > st0.experts ? 100.0 * (double)(st.experts_gpu - st0.experts_gpu) / (double)(st.experts - st0.experts) : 0.0);
            if (st.spec_steps > st0.spec_steps)
                printf("MTP: %llu verify passes, %.1f%% drafts accepted, %.2f tokens per pass\n", (unsigned long long)(st.spec_steps - st0.spec_steps),
                       100.0 * (double)(st.spec_accepted - st0.spec_accepted) / (double)(st.spec_steps - st0.spec_steps),
                       (double)(st.spec_steps - st0.spec_steps + st.spec_accepted - st0.spec_accepted) / (double)(st.spec_steps - st0.spec_steps));
            fflush(stdout);
        }
    }
    q4e_engine_free(e);
    return 0;
}
