/* Minimal read-only GGUF v3 loader: maps every split and indexes metadata and tensors. */
#include "gguf.h"
#include "util.h"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

static void map_file(gg_map *m, const char *path) {
    memset(m, 0, sizeof(*m));
    snprintf(m->path, sizeof m->path, "%s", path);
#ifdef _WIN32
    HANDLE h = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, NULL);
    if (h == INVALID_HANDLE_VALUE) { fprintf(stderr, "q4e: cannot open %s\n", path); exit(1); }
    LARGE_INTEGER sz;
    if (!GetFileSizeEx(h, &sz)) q4e_die("GetFileSizeEx failed");
    HANDLE hm = CreateFileMappingA(h, NULL, PAGE_READONLY, 0, 0, NULL);
    if (!hm) q4e_die("CreateFileMapping failed");
    void *base = MapViewOfFile(hm, FILE_MAP_READ, 0, 0, 0);
    if (!base) q4e_die("MapViewOfFile failed");
    m->base = base; m->size = (uint64_t)sz.QuadPart; m->h_file = h; m->h_map = hm; m->fd = -1;
#else
    int fd = open(path, O_RDONLY);
    if (fd < 0) { fprintf(stderr, "q4e: cannot open %s\n", path); exit(1); }
    struct stat st;
    if (fstat(fd, &st) != 0) q4e_die("fstat failed");
    void *base = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    if (base == MAP_FAILED) q4e_die("mmap failed");
    m->base = base; m->size = (uint64_t)st.st_size; m->fd = fd;
#endif
}

static void unmap_file(gg_map *m) {
#ifdef _WIN32
    if (m->base) UnmapViewOfFile(m->base);
    if (m->h_map) CloseHandle((HANDLE)m->h_map);
    if (m->h_file) CloseHandle((HANDLE)m->h_file);
#else
    if (m->base) munmap(m->base, (size_t)m->size);
    if (m->fd >= 0) close(m->fd);
#endif
    memset(m, 0, sizeof(*m));
}

typedef struct { const uint8_t *p, *end; } cursor;

static void need(cursor *c, uint64_t n) { if ((uint64_t)(c->end - c->p) < n) q4e_die("truncated GGUF header"); }
static uint32_t rd_u32(cursor *c) { uint32_t v; need(c, 4); memcpy(&v, c->p, 4); c->p += 4; return v; }
static uint64_t rd_u64(cursor *c) { uint64_t v; need(c, 8); memcpy(&v, c->p, 8); c->p += 8; return v; }

static char *rd_str(cursor *c) {
    const uint64_t n = rd_u64(c);
    need(c, n);
    char *s = q4e_malloc((size_t)n + 1);
    memcpy(s, c->p, (size_t)n);
    s[n] = 0;
    c->p += n;
    return s;
}

static void skip_str(cursor *c) { const uint64_t n = rd_u64(c); need(c, n); c->p += n; }

static uint64_t scalar_size(uint32_t t) {
    switch (t) {
    case GV_U8: case GV_I8: case GV_BOOL: return 1;
    case GV_U16: case GV_I16: return 2;
    case GV_U32: case GV_I32: case GV_F32: return 4;
    case GV_U64: case GV_I64: case GV_F64: return 8;
    default: return 0;
    }
}

static void add_split(gg_file *f, const char *path, int split) {
    if (f->nmaps >= 8) q4e_die("too many GGUF splits");
    gg_map *m = &f->maps[f->nmaps++];
    map_file(m, path);
    cursor c = { (const uint8_t *)m->base, (const uint8_t *)m->base + m->size };
    if (rd_u32(&c) != 0x46554747u) q4e_die("not a GGUF file");
    const uint32_t version = rd_u32(&c);
    if (version < 2) q4e_die("unsupported GGUF version");
    const uint64_t nt = rd_u64(&c), nkv = rd_u64(&c);
    uint64_t alignment = 32;

    f->kv = realloc(f->kv, (f->nkv + nkv) * sizeof(gg_kv));
    if (!f->kv) q4e_die("out of memory");
    for (uint64_t i = 0; i < nkv; i++) {
        gg_kv *kv = &f->kv[f->nkv++];
        memset(kv, 0, sizeof(*kv));
        kv->key = rd_str(&c);
        kv->type = rd_u32(&c);
        kv->n = 1;
        if (kv->type == GV_STR) {
            kv->val = c.p;
            skip_str(&c);
        } else if (kv->type == GV_ARR) {
            kv->arr_type = rd_u32(&c);
            kv->n = rd_u64(&c);
            kv->val = c.p;
            if (kv->arr_type == GV_STR) {
                for (uint64_t j = 0; j < kv->n; j++) skip_str(&c);
            } else {
                const uint64_t es = scalar_size(kv->arr_type);
                if (!es) q4e_die("unsupported GGUF array type");
                need(&c, es * kv->n);
                c.p += es * kv->n;
            }
        } else {
            const uint64_t es = scalar_size(kv->type);
            if (!es) q4e_die("unsupported GGUF value type");
            kv->val = c.p;
            need(&c, es);
            c.p += es;
        }
        if (!strcmp(kv->key, "general.alignment")) {
            uint32_t a; memcpy(&a, kv->val, 4); alignment = a;
        }
    }

    const size_t t0 = f->nt;
    f->t = realloc(f->t, (f->nt + nt) * sizeof(gg_tensor));
    if (!f->t) q4e_die("out of memory");
    uint64_t *offs = q4e_malloc((size_t)nt * sizeof(uint64_t));
    for (uint64_t i = 0; i < nt; i++) {
        gg_tensor *t = &f->t[f->nt++];
        memset(t, 0, sizeof(*t));
        t->name = rd_str(&c);
        t->ndim = rd_u32(&c);
        if (t->ndim > 4) q4e_die("tensor rank > 4");
        for (uint32_t d = 0; d < 4; d++) t->dim[d] = 1;
        for (uint32_t d = 0; d < t->ndim; d++) t->dim[d] = rd_u64(&c);
        t->type = rd_u32(&c);
        offs[i] = rd_u64(&c);
        t->split = split;
    }
    const uint64_t header = (uint64_t)(c.p - (const uint8_t *)m->base);
    const uint64_t data0 = (header + alignment - 1) / alignment * alignment;
    for (uint64_t i = 0; i < nt; i++) {
        gg_tensor *t = &f->t[t0 + i];
        uint64_t rows = t->dim[1] * t->dim[2] * t->dim[3];
        t->nbytes = (uint64_t)gg_row_bytes(t->type, t->dim[0]) * rows;
        if (data0 + offs[i] + t->nbytes > m->size) q4e_die("tensor data past end of file");
        t->data = (const uint8_t *)m->base + data0 + offs[i];
    }
    free(offs);
}

void gg_open(gg_file *f, const char *path) {
    memset(f, 0, sizeof(*f));
    const char *tag = strstr(path, "-00001-of-");
    if (!tag) {
        add_split(f, path, 0);
        return;
    }
    const int count = atoi(tag + 10);
    if (count < 1 || count > 8) q4e_die("bad split count in file name");
    const size_t len = strlen(path);
    char *p = q4e_malloc(len + 1);
    for (int s = 0; s < count; s++) {
        memcpy(p, path, len + 1);
        char num[8];
        snprintf(num, sizeof(num), "%05d", s + 1);
        memcpy(p + (tag - path) + 1, num, 5);
        add_split(f, p, s);
    }
    free(p);
}

int gg_unmap_split_if_only(gg_file *f, int i, const char *keep) {
    if (i < 0 || i >= f->nmaps || !f->maps[i].base) return 0;
    for (size_t k = 0; keep && k < f->nt; k++)
        if (f->t[k].split == i && strcmp(f->t[k].name, keep)) return 0;
    gg_map *m = &f->maps[i];
#ifdef _WIN32
    UnmapViewOfFile(m->base);
    CloseHandle((HANDLE)m->h_map);
    CloseHandle((HANDLE)m->h_file);   /* with it open the section lingers and reads stay serialized */
    m->h_map = m->h_file = NULL;
#else
    munmap(m->base, m->size);
    if (m->fd >= 0) close(m->fd);
    m->fd = -1;
#endif
    m->base = NULL;
    for (size_t k = 0; k < f->nt; k++) if (f->t[k].split == i) f->t[k].data = NULL;
    return 1;
}

void gg_close(gg_file *f) {
    for (size_t i = 0; i < f->nkv; i++) free(f->kv[i].key);
    for (size_t i = 0; i < f->nt; i++) free(f->t[i].name);
    free(f->kv);
    free(f->t);
    for (int i = 0; i < f->nmaps; i++) unmap_file(&f->maps[i]);
    memset(f, 0, sizeof(*f));
}

const gg_kv *gg_find_kv(const gg_file *f, const char *key) {
    for (size_t i = 0; i < f->nkv; i++) if (!strcmp(f->kv[i].key, key)) return &f->kv[i];
    return NULL;
}

const gg_tensor *gg_find(const gg_file *f, const char *name) {
    for (size_t i = 0; i < f->nt; i++) if (!strcmp(f->t[i].name, name)) return &f->t[i];
    return NULL;
}

const gg_tensor *gg_need(const gg_file *f, const char *name) {
    const gg_tensor *t = gg_find(f, name);
    if (!t) { fprintf(stderr, "q4e: missing tensor %s\n", name); exit(1); }
    return t;
}

static int64_t scalar_int(uint32_t type, const uint8_t *p) {
    switch (type) {
    case GV_U8: return *p;
    case GV_I8: return (int8_t)*p;
    case GV_BOOL: return *p != 0;
    case GV_U16: { uint16_t v; memcpy(&v, p, 2); return v; }
    case GV_I16: { int16_t v; memcpy(&v, p, 2); return v; }
    case GV_U32: { uint32_t v; memcpy(&v, p, 4); return v; }
    case GV_I32: { int32_t v; memcpy(&v, p, 4); return v; }
    case GV_U64: { uint64_t v; memcpy(&v, p, 8); return (int64_t)v; }
    case GV_I64: { int64_t v; memcpy(&v, p, 8); return v; }
    default: q4e_die("metadata value is not an integer");
    }
}

uint64_t gg_kv_uint_or(const gg_file *f, const char *key, uint64_t dflt) {
    const gg_kv *kv = gg_find_kv(f, key);
    if (!kv) return dflt;
    return (uint64_t)scalar_int(kv->type, kv->val);
}

uint64_t gg_kv_uint(const gg_file *f, const char *key) {
    const gg_kv *kv = gg_find_kv(f, key);
    if (!kv) { fprintf(stderr, "q4e: missing metadata %s\n", key); exit(1); }
    return (uint64_t)scalar_int(kv->type, kv->val);
}

double gg_kv_float(const gg_file *f, const char *key) {
    const gg_kv *kv = gg_find_kv(f, key);
    if (!kv) { fprintf(stderr, "q4e: missing metadata %s\n", key); exit(1); }
    if (kv->type == GV_F32) { float v; memcpy(&v, kv->val, 4); return v; }
    if (kv->type == GV_F64) { double v; memcpy(&v, kv->val, 8); return v; }
    return (double)scalar_int(kv->type, kv->val);
}

uint64_t gg_kv_arr_len(const gg_file *f, const char *key) {
    const gg_kv *kv = gg_find_kv(f, key);
    return kv && kv->type == GV_ARR ? kv->n : 0;
}

int64_t gg_kv_arr_int(const gg_file *f, const char *key, uint64_t i) {
    const gg_kv *kv = gg_find_kv(f, key);
    if (!kv || kv->type != GV_ARR || i >= kv->n) { fprintf(stderr, "q4e: bad metadata array %s\n", key); exit(1); }
    return scalar_int(kv->arr_type, kv->val + i * scalar_size(kv->arr_type));
}

size_t gg_row_bytes(uint32_t type, uint64_t n) {
    switch (type) {
    case GG_F32: return (size_t)n * 4;
    case GG_F16: case GG_BF16: return (size_t)n * 2;
    case GG_I64: return (size_t)n * 8;
    case GG_Q4_0: return (size_t)(n / 32) * 18;
    case GG_Q4_1: return (size_t)(n / 32) * 20;
    case GG_Q8_0: return (size_t)(n / 32) * 34;
    case GG_IQ4_NL: return (size_t)(n / 32) * 18;
    case GG_Q4_K: return (size_t)(n / 256) * 144;
    case GG_Q5_K: return (size_t)(n / 256) * 176;
    case GG_Q6_K: return (size_t)(n / 256) * 210;
    case GG_IQ4_XS: return (size_t)(n / 256) * 136;
    default: fprintf(stderr, "q4e: unsupported tensor type %u\n", type); exit(1);
    }
}

const char *gg_type_name(uint32_t type) {
    switch (type) {
    case GG_F32: return "F32"; case GG_F16: return "F16"; case GG_BF16: return "BF16"; case GG_I64: return "I64";
    case GG_Q4_0: return "Q4_0"; case GG_Q4_1: return "Q4_1"; case GG_Q8_0: return "Q8_0"; case GG_IQ4_NL: return "IQ4_NL";
    case GG_Q4_K: return "Q4_K"; case GG_Q5_K: return "Q5_K"; case GG_Q6_K: return "Q6_K"; case GG_IQ4_XS: return "IQ4_XS";
    default: return "?";
    }
}

/* Tensors of the GGUF at `path` replace the tensors of the same name in f (a weight variant such as
 * an "abliterated" model stored as the changed tensors only). The file becomes one more split of f. */
int gg_overlay(gg_file *f, const char *path) {
    if (f->nmaps >= 8) q4e_die("too many GGUF splits for an overlay");
    gg_file o;
    memset(&o, 0, sizeof(o));
    add_split(&o, path, f->nmaps);
    int n = 0, ntype = 0;
    for (size_t i = 0; i < o.nt; i++) {
        const gg_tensor *src = &o.t[i];
        gg_tensor *dst = NULL;
        for (size_t k = 0; k < f->nt; k++) if (!strcmp(f->t[k].name, src->name)) { dst = &f->t[k]; break; }
        if (!dst) { fprintf(stderr, "q4e: overlay tensor %s not in the model, ignored\n", src->name); continue; }
        if (dst->ndim != src->ndim || memcmp(dst->dim, src->dim, sizeof(dst->dim)))
            { fprintf(stderr, "q4e: overlay tensor %s has another shape\n", src->name); q4e_die("bad overlay"); }
        if (dst->type != src->type && getenv("Q4E_VERBOSE"))
            fprintf(stderr, "q4e: overlay tensor %s is %s instead of %s\n", src->name, gg_type_name(src->type), gg_type_name(dst->type));
        if (dst->type != src->type) ntype++;
        dst->type = src->type; dst->data = src->data; dst->nbytes = src->nbytes; dst->split = f->nmaps;
        n++;
    }
    if (ntype) fprintf(stderr, "q4e: %d overlay tensors change the weight type\n", ntype);
    f->maps[f->nmaps++] = o.maps[0];
    for (size_t i = 0; i < o.nkv; i++) free(o.kv[i].key);
    for (size_t i = 0; i < o.nt; i++) free(o.t[i].name);
    free(o.kv); free(o.t);
    return n;
}
