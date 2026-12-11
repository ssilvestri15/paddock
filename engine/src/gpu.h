#ifndef Q4E_GPU_H
#define Q4E_GPU_H

#include <stdio.h>
#include "model.h"

#ifdef __cplusplus
extern "C" {
#endif

/* The model trunk on the GPU: everything except the routed experts.
 * Weights stay in their GGUF formats in VRAM. One token runs as a sequence of
 * kernels on one stream; per layer the routed-expert input (x, ids, weights) goes
 * to host memory and the routed result comes back.
 *
 * Two ways to drive it:
 *  - step mode (q4e_gpu_layer_pre / q4e_gpu_layer_post): the host synchronizes per layer.
 *  - graph mode (q4e_gpu_graph_*): one CUDA Graph per token; per layer a GPU kernel
 *    publishes the expert request in mapped host memory and spins until the CPU posts
 *    the result (see hybrid.c). */

typedef struct q4e_gpu q4e_gpu;

/* Host-mapped exchange area for one layer's routed experts. */
typedef struct {
    volatile int32_t req_seq;      /* bumped by the GPU when x/ids/w are valid */
    volatile int32_t done_seq;     /* set by the CPU to req_seq when y is valid */
    int32_t pad[14];
    int32_t ids[16];
    float w[16];
    float x[4096];                 /* mixed input (n_embd) */
    float y[4096];                 /* routed output (n_embd) */
} q4e_xchg;

q4e_gpu *q4e_gpu_new(const q4e_model *m, uint32_t ctx_cap);
void q4e_gpu_free(q4e_gpu *g);
void q4e_gpu_reset(q4e_gpu *g);                 /* clears recurrent state and caches */
uint64_t q4e_gpu_vram_bytes(const q4e_gpu *g);
/* Sequence state (recurrent states, first pos rows of the caches): size, and save to / load from a file. */
uint64_t q4e_gpu_state_bytes(q4e_gpu *g, uint32_t pos);
int q4e_gpu_state_io(q4e_gpu *g, uint32_t pos, FILE *f, int save);

/* ---- step mode ---- */
/* Starts a token: embeds `token`; `ple_emb` is the n-gram embedding (n_embd floats). */
void q4e_gpu_token_begin(q4e_gpu *g, int32_t token, uint32_t pos, const float *ple_emb);
/* Runs layer il up to the router; returns x (n_embd), ids and weights of the routed experts. */
void q4e_gpu_layer_pre(q4e_gpu *g, uint32_t il, float *x, int32_t *ids, float *w);
/* Adds the routed result and finishes layer il. */
void q4e_gpu_layer_post(q4e_gpu *g, uint32_t il, const float *routed);
/* Output head: logits (n_vocab floats, may be NULL) and argmax. */
int32_t q4e_gpu_token_end(q4e_gpu *g, float *logits);
/* Debug: copies the residual streams (n_hc * n_embd). */
void q4e_gpu_get_residual(q4e_gpu *g, float *R);

/* Debug: runs one token with zero routed experts and prints GPU time per kernel group. */
void q4e_gpu_profile_token(q4e_gpu *g, int32_t token, uint32_t pos);
void q4e_gpu_bench_mv(q4e_gpu *g);
void q4e_gpu_test_mvb(q4e_gpu *g);

/* Batched prompt processing: Q4E_BATCH consecutive tokens per graph launch, layer by layer, in two
 * halves of Q4E_HALF tokens. Every trunk matrix is read once per half; the halves are pipelined so
 * the GPU advances one half while the CPU computes the other's routed experts. The host fills
 * q4e_batch_in (tokens, first position, n-gram embeddings), launches, then answers for every layer
 * il the request of half 0 (slot il) and of half 1 (slot Q4E_MAX_LAYERS + il), in that order, and
 * waits for done_seq. No logits: the last prompt token goes through the normal step. */
#define Q4E_HALF 8
#define Q4E_BATCH 16
typedef struct {
    volatile int32_t req_seq;
    volatile int32_t done_seq;
    int32_t pad[14];
    int32_t ids[Q4E_HALF][16];        /* -(id + 1): computed on the GPU from the VRAM cache */
    float w[Q4E_HALF][16];
    float x[Q4E_HALF][4096];
    float y[Q4E_HALF][4096];
} q4e_xchgB;
typedef struct {
    int32_t tokens[Q4E_BATCH];
    int32_t pos0, seq;
    volatile int32_t done_seq;
    int32_t pad[5];
    float ple_emb[Q4E_BATCH][2048];
} q4e_batch_in;
q4e_xchgB *q4e_gpu_xchgB(q4e_gpu *g);          /* 2 * Q4E_MAX_LAYERS slots */
q4e_batch_in *q4e_gpu_batch_in(q4e_gpu *g);
int32_t q4e_gpu_batch_launch(q4e_gpu *g);      /* returns the batch sequence number */


/* Big batches for long prompts (Q4E_BBN tokens per launch, two halves of Q4E_BBH): the trunk matrices are
 * multiplied on the tensor cores (int8 mma), and the CPU computes the routed experts of a whole half grouped by
 * expert (q4e_moe_grouped). Same protocol as the small batches: for every layer il the host answers the slot of
 * half 0 (il) then of half 1 (Q4E_MAX_LAYERS + il). ids < 0: computed on the GPU (VRAM cache), skip. */
#define Q4E_BBH 128
#define Q4E_BBN (2 * Q4E_BBH)
#define Q4E_BBK 8
typedef struct {
    volatile int32_t req_seq; int32_t pad0[15];
    volatile int32_t done_seq; int32_t pad1[15];
    int32_t ids[Q4E_BBH * Q4E_BBK];
    float w[Q4E_BBH * Q4E_BBK];
    float x[Q4E_BBH][2048];
    float y[Q4E_BBH][2048];
} q4e_xchgBB;
typedef struct {
    int32_t tokens[Q4E_BBN];
    int32_t pos0, seq;
    volatile int32_t done_seq;
    int32_t pad[13];
    float ple_emb[Q4E_BBN][2048];
} q4e_bb_in;
/* Maps KV memory for positions [0, npos) (call before a launch that writes them). */
void q4e_gpu_kv_ensure(q4e_gpu *g, uint32_t npos);
/* 0 when the model does not fit the big-batch kernels (then the small batches are used). */
int q4e_gpu_bb_ok(q4e_gpu *g);
q4e_xchgBB *q4e_gpu_xchgBB(q4e_gpu *g);        /* 2 * Q4E_MAX_LAYERS slots; allocates on first use */
q4e_bb_in *q4e_gpu_bb_in(q4e_gpu *g);
int32_t q4e_gpu_bb_launch(q4e_gpu *g);         /* returns the sequence number */

/* Uploads routed experts to VRAM in the given priority order (entries il * n_expert + e) until
 * free VRAM - reserve_bytes is used; returns the number cached. Call before the first graph launch. */
uint32_t q4e_gpu_expert_cache(q4e_gpu *g, const uint32_t *order, uint32_t n, uint64_t reserve_bytes);   /* prints matvec bandwidth per trunk matrix kind */

/* ---- graph mode ---- */
/* Exchange slots, one per trunk layer, in mapped host memory. */
q4e_xchg *q4e_gpu_xchg(q4e_gpu *g);
/* Host-mapped per-token inputs read by the graph. */
typedef struct {
    int32_t token, pos;
    int32_t use_sampled;           /* 1: take the token from the previous step's sample */
    volatile int32_t ple_seq;      /* set to the token's sequence number once ple_emb is valid */
    float temperature, top_p;
    uint32_t top_k;
    uint32_t seed;
    float presence;                /* presence penalty: subtracted from the logits of the tokens marked as seen */
    float ple_emb[2048];
} q4e_tok_in;
typedef struct {
    volatile int32_t seq;          /* bumped when the token below is valid */
    int32_t token;
    float prob;
    int32_t pad[13];
} q4e_tok_out;
q4e_tok_in *q4e_gpu_tok_in(q4e_gpu *g);
q4e_tok_out *q4e_gpu_tok_out(q4e_gpu *g);
/* Sequence number the next token will carry (1 for the first token after creation). */
int32_t q4e_gpu_next_seq(const q4e_gpu *g);
/* Builds (once) and launches the token graph asynchronously. */
void q4e_gpu_graph_launch(q4e_gpu *g, int head);   /* head 0: prompt token, no logits/sampling */
void q4e_gpu_graph_sync(q4e_gpu *g);
/* Copies the last logits computed by the graph (n_vocab floats). */
void q4e_gpu_get_logits(q4e_gpu *g, float *logits);
/* Presence penalty: sets the penalty and the tokens already present (the sampler then marks each token it
 * samples). n = 0 clears them. */
void q4e_gpu_set_presence(q4e_gpu *g, float presence, const int32_t *ids, int n);

/* ---- MTP speculative decoding (env Q4E_MTP=1 at q4e_gpu_new: the nextn layer goes to the GPU) ----
 * Verify: the batch graph on 2 tokens (batch_in tokens[0..1], pos0, ple_emb[0..1]) with an output head
 * and a sample per token (verify_out[0..1]); the recurrent states after the first token are kept, and
 * q4e_gpu_spec_restore puts them back when the draft is rejected. It requests one CPU expert answer per
 * trunk layer in xchgB slot il (half 0, 2 tokens).
 * MTP: the nextn layer for nb tokens: token b at position idx0 + b, with the trunk output of the previous
 * position as input; its routed experts are requested in xchgB slot n_trunk (and Q4E_MAX_LAYERS + n_trunk
 * for tokens 8..15). Kinds:
 *   Q4E_MTP_FILL16: the 16 tokens of the last prompt batch (inputs: the saved state, then the batch views)
 *   Q4E_MTP_FILL1:  1 token, input the saved state (prompt step)
 *   Q4E_MTP_DRAFT1: 1 token, input the last step's trunk output; drafts the next token
 *   Q4E_MTP_DRAFT2: 2 tokens, inputs the verify graph's two trunk outputs; drafts after the second
 * done/draft in q4e_mtp_out. */
typedef struct { int32_t tokens[Q4E_BATCH]; int32_t idx0; int32_t pad[15]; } q4e_mtp_in;
typedef struct { volatile int32_t seq; int32_t draft; int32_t pad[14]; } q4e_mtp_out;
enum { Q4E_MTP_FILL16 = 0, Q4E_MTP_FILL1, Q4E_MTP_DRAFT1, Q4E_MTP_DRAFT2, Q4E_MTP_KINDS };
int q4e_gpu_mtp_ready(const q4e_gpu *g);
int32_t q4e_gpu_mtp_launch(q4e_gpu *g, int kind, const int32_t *tokens, int32_t idx0);   /* returns the MTP sequence number */
q4e_mtp_out *q4e_gpu_mtp_out(q4e_gpu *g);
void q4e_gpu_save_trunk_out(q4e_gpu *g);        /* saved state = the last step's trunk output */
int32_t q4e_gpu_verify_launch(q4e_gpu *g);      /* returns the batch sequence number */
q4e_tok_out *q4e_gpu_verify_out(q4e_gpu *g);    /* 2 entries */
void q4e_gpu_spec_restore(q4e_gpu *g);

#ifdef __cplusplus
}
#endif

#endif
