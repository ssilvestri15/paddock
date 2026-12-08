/* q4ref: run the CPU reference over a token sequence.
 *   q4ref -m MODEL.gguf (--tokens 1,2,3 | --tokens-file F) [--top N] [--dump logits.f32] [--info]
 * Prints one JSON line per position with the top-N log-probabilities of the next token.
 * --dump writes n_positions x n_vocab float32 logits, row-major. */
#include "../src/model.h"
#include "../src/ref.h"
#include "../src/util.h"
#include <time.h>

static double now_s(void) { return (double)clock() / CLOCKS_PER_SEC; }

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
static double wall_s(void) {
    LARGE_INTEGER f, c;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart / (double)f.QuadPart;
}
#else
static double wall_s(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
#endif

static int32_t *parse_tokens(const char *s, uint32_t *n) {
    uint32_t cap = 64, k = 0;
    int32_t *v = q4e_malloc(cap * sizeof(int32_t));
    const char *p = s;
    while (*p) {
        while (*p && !(*p >= '0' && *p <= '9') && *p != '-') p++;
        if (!*p) break;
        char *end;
        long t = strtol(p, &end, 10);
        if (end == p) break;
        if (k == cap) { cap *= 2; v = realloc(v, cap * sizeof(int32_t)); if (!v) q4e_die("out of memory"); }
        v[k++] = (int32_t)t;
        p = end;
    }
    *n = k;
    return v;
}

static char *read_file(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "q4ref: cannot read %s\n", path); exit(1); }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *s = q4e_malloc((size_t)n + 1);
    if (fread(s, 1, (size_t)n, f) != (size_t)n) q4e_die("short read");
    s[n] = 0;
    fclose(f);
    return s;
}

int main(int argc, char **argv) {
    const char *model = NULL, *tokens = NULL, *tokens_file = NULL, *dump = NULL;
    int top = 10, info = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-m") && i + 1 < argc) model = argv[++i];
        else if (!strcmp(argv[i], "--tokens") && i + 1 < argc) tokens = argv[++i];
        else if (!strcmp(argv[i], "--tokens-file") && i + 1 < argc) tokens_file = argv[++i];
        else if (!strcmp(argv[i], "--dump") && i + 1 < argc) dump = argv[++i];
        else if (!strcmp(argv[i], "--top") && i + 1 < argc) top = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--info")) info = 1;
        else { fprintf(stderr, "q4ref: unknown argument %s\n", argv[i]); return 2; }
    }
    if (!model) { fprintf(stderr, "usage: q4ref -m MODEL.gguf (--tokens ... | --tokens-file F) [--top N] [--dump F] [--info]\n"); return 2; }

    double t0 = wall_s();
    q4e_model m;
    q4e_model_load(&m, model);
    q4e_model_print(&m);
    fprintf(stderr, "q4ref: loaded in %.2f s\n", wall_s() - t0);
    if (info) {
        for (size_t i = 0; i < m.gg.nt; i++) {
            const gg_tensor *t = &m.gg.t[i];
            if (strncmp(t->name, "blk.", 4) == 0 && strncmp(t->name, "blk.0.", 6) != 0 && strncmp(t->name, "blk.3.", 6) != 0) continue;
            fprintf(stderr, "  %-44s %-7s [%llu, %llu, %llu]\n", t->name, gg_type_name(t->type),
                    (unsigned long long)t->dim[0], (unsigned long long)t->dim[1], (unsigned long long)t->dim[2]);
        }
    }
    uint32_t n = 0;
    int32_t *toks = NULL;
    if (tokens) toks = parse_tokens(tokens, &n);
    else if (tokens_file) { char *s = read_file(tokens_file); toks = parse_tokens(s, &n); free(s); }
    if (!n) { q4e_model_free(&m); return info ? 0 : 2; }

    q4e_ref_state st;
    q4e_ref_init(&st, &m, n + 8);
    const uint32_t V = m.c.n_vocab;
    float *logits = q4e_malloc((size_t)V * sizeof(float));
    FILE *df = dump ? fopen(dump, "wb") : NULL;
    if (dump && !df) q4e_die("cannot open dump file");
    int32_t *best = q4e_malloc((size_t)(top > 0 ? top : 1) * sizeof(int32_t));
    for (uint32_t p = 0; p < n; p++) {
        const double ts = wall_s(), cs = now_s();
        q4e_ref_forward(&m, &st, toks[p], p, logits);
        const double dt = wall_s() - ts;
        if (df && fwrite(logits, sizeof(float), V, df) != V) q4e_die("dump write failed");
        double mx = -1e300, sum = 0.0;
        for (uint32_t v = 0; v < V; v++) if (logits[v] > mx) mx = logits[v];
        for (uint32_t v = 0; v < V; v++) sum += exp((double)logits[v] - mx);
        const double lse = mx + log(sum);
        for (int k = 0; k < top; k++) {
            int32_t b = -1;
            for (uint32_t v = 0; v < V; v++) {
                int used = 0;
                for (int j = 0; j < k; j++) used |= best[j] == (int32_t)v;
                if (!used && (b < 0 || logits[v] > logits[b])) b = (int32_t)v;
            }
            best[k] = b;
        }
        printf("{\"pos\":%u,\"token\":%d,\"sec\":%.3f,\"top\":[", p, toks[p], dt);
        for (int k = 0; k < top; k++) printf("%s[%d,%.6f]", k ? "," : "", best[k], logits[best[k]] - lse);
        printf("]}\n");
        fflush(stdout);
        (void)cs;
    }
    if (df) fclose(df);
    free(best); free(logits); free(toks);
    q4e_ref_free(&st);
    q4e_model_free(&m);
    return 0;
}
