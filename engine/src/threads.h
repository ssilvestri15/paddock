#ifndef Q4E_THREADS_H
#define Q4E_THREADS_H

#include <stdint.h>

/* A spin-waiting worker pool pinned to cores. The calling thread is worker 0.
 * Jobs are dispatched with q4e_pool_run; inside a job, workers may meet at
 * q4e_pool_barrier and share work through the pool's chunk counters. */

typedef struct q4e_pool q4e_pool;
typedef void (*q4e_job_fn)(void *ctx, int tid, int nth);

enum {
    Q4E_CORES_P = 1,        /* one thread per performance core */
    Q4E_CORES_P_SMT = 2,    /* plus the second hyper-thread of each P core */
    Q4E_CORES_E = 4,        /* efficiency cores that share the L3 */
    Q4E_CORES_LPE = 8,      /* low-power E cores outside the L3 */
};

typedef struct {
    int n_p, n_p_smt, n_e, n_lpe;
} q4e_cpu_topology;

void q4e_cpu_topology_get(q4e_cpu_topology *t);

/* Creates a pool over the cores selected by `mask` (Q4E_CORES_*), at most `max_threads`
 * threads (0 = no limit). P cores come first, then E cores, then SMT siblings. */
q4e_pool *q4e_pool_create(unsigned mask, int max_threads);
void q4e_pool_destroy(q4e_pool *p);
int q4e_pool_size(const q4e_pool *p);
/* Logical processor index each worker is pinned to (-1 if unpinned). */
int q4e_pool_cpu(const q4e_pool *p, int tid);

void q4e_pool_run(q4e_pool *p, q4e_job_fn fn, void *ctx);
void q4e_pool_barrier(q4e_pool *p);

/* Shared work counters: reset before q4e_pool_run, then claim with fetch-add. */
#define Q4E_POOL_COUNTERS 8
void q4e_pool_reset_counters(q4e_pool *p);
int64_t q4e_pool_next(q4e_pool *p, int counter, int64_t step);

/* Small atomic helpers (full barriers) for job code. */
int64_t q4e_atomic_add(volatile int64_t *a, int64_t v);   /* returns the old value */
int64_t q4e_atomic_load(volatile int64_t *a);
void q4e_atomic_store(volatile int64_t *a, int64_t v);
void q4e_cpu_relax(void);

#endif
