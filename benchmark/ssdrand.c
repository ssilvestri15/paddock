// Random O_DIRECT reads of a given size from a file with N threads: IOPS, latency, bandwidth.
// gcc -O2 -pthread ssdrand.c -o ssdrand ; ./ssdrand FILE BLOCK THREADS SECONDS
#define _GNU_SOURCE
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static const char *path; static size_t bs, fsz; static double dur; static long ops[64]; static double lat[64];
static void *run(void *a) {
    long id = (long)a; int fd = open(path, O_RDONLY | O_DIRECT); void *b; posix_memalign(&b, 4096, bs);
    unsigned s = 77 + id * 131; double t0 = now(), end = t0 + dur; long n = 0; double L = 0;
    while (now() < end) {
        s = s * 1664525u + 1013904223u; uint64_t r = ((uint64_t)s << 20) ^ (uint64_t)rand_r(&s);
        off_t off = (off_t)(r % (fsz / bs)) * bs; double t1 = now();
        if (pread(fd, b, bs, off) != (ssize_t)bs) { perror("pread"); break; }
        L += now() - t1; n++;
    }
    ops[id] = n; lat[id] = L; close(fd); return 0;
}
int main(int c, char **v) {
    path = v[1]; bs = atol(v[2]); int T = atoi(v[3]); dur = atof(v[4]);
    struct stat st; stat(path, &st); fsz = st.st_size; pthread_t th[64];
    for (long i = 0; i < T; i++) pthread_create(&th[i], 0, run, (void *)i);
    long n = 0; double L = 0; for (int i = 0; i < T; i++) { pthread_join(th[i], 0); n += ops[i]; L += lat[i]; }
    printf("block=%6zu threads=%2d  IOPS=%8.0f  avg_lat=%6.1f us  bw=%7.1f MB/s\n", bs, T, n / dur, L / n * 1e6, n * bs / dur / 1e6);
    return 0;
}
