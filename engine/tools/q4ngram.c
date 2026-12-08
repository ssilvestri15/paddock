/* Cold n-gram fetch latency: q4ngram -m MODEL [--tokens N]. Random table rows, RAM cache off,
 * so every row is an unbuffered SSD read; compares IoRing, overlapped ReadFile and the mapping. */
#include "../src/model.h"
#include "../src/ngram.h"
#include "../src/util.h"
#include <stdlib.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
static double now_s(void) { LARGE_INTEGER f, c; QueryPerformanceFrequency(&f); QueryPerformanceCounter(&c); return (double)c.QuadPart / (double)f.QuadPart; }
#endif

static uint64_t rng(uint64_t *s) { *s ^= *s << 13; *s ^= *s >> 7; *s ^= *s << 17; return *s; }

static int cmpd(const void *a, const void *b) { const double x = *(const double *)a, y = *(const double *)b; return x < y ? -1 : x > y; }

int main(int argc, char **argv) {
    const char *model = NULL; int nt = 400, nr = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-m") && i + 1 < argc) model = argv[++i];
        else if (!strcmp(argv[i], "--tokens") && i + 1 < argc) nt = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--rows") && i + 1 < argc) nr = atoi(argv[++i]);   /* rows per fetch (<= ple_heads) */
    }
    if (!model) { fprintf(stderr, "usage: q4ngram -m MODEL [--tokens N]\n"); return 2; }
    q4e_model m;
    q4e_model_load(&m, model);
    const uint32_t H = m.c.ple_heads, D = m.c.ple_head_dim;
    if (nr > 0 && (uint32_t)nr < H) m.c.ple_heads = (uint32_t)nr;
    float *emb = q4e_malloc((size_t)H * D * sizeof(float));
    double *lat = q4e_malloc(nt * sizeof(double));
    const char *names[3] = { "mapping (page faults)", "overlapped ReadFile", "IoRing" };
    for (int mode = 0; mode <= 2; mode++) {   /* the mapping first: the others drop it */
        _putenv_s("Q4E_NGRAM_IO", mode == 1 ? "overlapped" : "");
        q4e_ngram *n = q4e_ngram_new(&m, 0, mode == 0);
        if (q4e_ngram_backend(n) != mode) { printf("%-22s: not available\n", names[mode]); q4e_ngram_free(n); continue; }
        uint64_t seed = 0x1234567ull + (uint64_t)mode * 77;
        uint64_t rows[64];
        for (int t = 0; t < nt; t++) {
            for (uint32_t h = 0; h < m.c.ple_heads; h++) rows[h] = rng(&seed) % m.ngram.nrows;
            const double t0 = now_s();
            q4e_ngram_fetch(n, rows, emb);
            lat[t] = now_s() - t0;
        }
        double s = 0; for (int t = 0; t < nt; t++) s += lat[t];
        qsort(lat, nt, sizeof(double), cmpd);
        printf("%-22s: %d fetches x %u rows, mean %.3f ms, p50 %.3f ms, p99 %.3f ms\n", names[mode], nt, m.c.ple_heads,
               s / nt * 1e3, lat[nt / 2] * 1e3, lat[nt * 99 / 100] * 1e3);
        (void)H;
        q4e_ngram_free(n);
    }
    return 0;
}
