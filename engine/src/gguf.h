#ifndef Q4E_GGUF_H
#define Q4E_GGUF_H

#include <stddef.h>
#include <stdint.h>

/* GGML tensor types used by the Qwen4 GGUFs we read. */
enum {
    GG_F32 = 0, GG_F16 = 1, GG_Q4_0 = 2, GG_Q4_1 = 3, GG_Q8_0 = 8,
    GG_Q4_K = 12, GG_Q5_K = 13, GG_Q6_K = 14, GG_IQ4_NL = 20, GG_IQ4_XS = 23,
    GG_I64 = 27, GG_BF16 = 30
};

/* GGUF metadata value types. */
enum {
    GV_U8 = 0, GV_I8, GV_U16, GV_I16, GV_U32, GV_I32, GV_F32, GV_BOOL, GV_STR, GV_ARR, GV_U64, GV_I64, GV_F64
};

typedef struct {
    char *key;
    uint32_t type;      /* GV_* */
    uint32_t arr_type;  /* element type when type == GV_ARR */
    uint64_t n;         /* element count for arrays, 1 otherwise */
    const uint8_t *val; /* points into the mapped file (scalar or packed array) */
} gg_kv;

typedef struct {
    char *name;
    uint32_t type;
    uint32_t ndim;
    uint64_t dim[4];
    const uint8_t *data;
    uint64_t nbytes;
    int split;
} gg_tensor;

typedef struct {
    void *base;
    uint64_t size;
    void *h_file, *h_map; /* Windows handles; unused on POSIX */
    char path[512];
    int fd;
} gg_map;

typedef struct {
    gg_map maps[8];
    int nmaps;
    gg_kv *kv;
    size_t nkv;
    gg_tensor *t;
    size_t nt;
} gg_file;

/* Open a GGUF; if the name ends in -00001-of-0000N.gguf the other splits are opened too. */
void gg_open(gg_file *f, const char *path);
void gg_close(gg_file *f);
/* Drops the mapping of split i when no tensor but `keep` lives there (keep NULL: always; returns 1). Unbuffered reads
 * of a file are serialized by Windows while the file has a mapped view. */
int gg_unmap_split_if_only(gg_file *f, int i, const char *keep);

/* Replaces same-named tensors with those of another GGUF; returns how many. */
int gg_overlay(gg_file *f, const char *path);

const gg_kv *gg_find_kv(const gg_file *f, const char *key);
const gg_tensor *gg_find(const gg_file *f, const char *name);
const gg_tensor *gg_need(const gg_file *f, const char *name);

uint64_t gg_kv_uint(const gg_file *f, const char *key);          /* dies if missing */
uint64_t gg_kv_uint_or(const gg_file *f, const char *key, uint64_t dflt);
double gg_kv_float(const gg_file *f, const char *key);
int64_t gg_kv_arr_int(const gg_file *f, const char *key, uint64_t i);
uint64_t gg_kv_arr_len(const gg_file *f, const char *key);

/* Bytes of one row of `ncols` elements of `type`; dies on unknown types. */
size_t gg_row_bytes(uint32_t type, uint64_t ncols);
const char *gg_type_name(uint32_t type);

#endif
