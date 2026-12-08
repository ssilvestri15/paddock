// GPU: VRAM read bandwidth, PCIe H2D/D2H (pinned), zero-copy read, small round-trip latency.
// nvcc -O3 -arch=sm_89 gpubw.cu -o gpubw
#include <cstdio>
#include <cuda_runtime.h>
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("ERR %s: %s\n", #x, cudaGetErrorString(e)); return 1; } } while (0)

__global__ void rd(const int4 *p, size_t n, int4 *out) {
    int4 a = make_int4(0, 0, 0, 0);
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        int4 v = __ldg(p + i); a.x ^= v.x; a.y ^= v.y; a.z ^= v.z; a.w ^= v.w;
    }
    if (a.x == 0x7fffffff) *out = a;
}
__global__ void tiny(float *d) { d[threadIdx.x] += 1.f; }

int main() {
    cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, 0));
    printf("GPU %s  SMs=%d  L2=%d KB  smem/SM=%zu KB  regs/SM=%d  memBus=%d bit  cc=%d.%d\n", pr.name, pr.multiProcessorCount,
           pr.l2CacheSize / 1024, pr.sharedMemPerMultiprocessor / 1024, pr.regsPerMultiprocessor, pr.memoryBusWidth, pr.major, pr.minor);
    size_t fr, tot; cudaMemGetInfo(&fr, &tot); printf("VRAM free %.2f / %.2f GiB\n", fr / 1073741824., tot / 1073741824.);
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b); float ms;
    size_t n = (size_t)2 << 30; int4 *d, *o; CK(cudaMalloc(&d, n)); CK(cudaMalloc(&o, 64)); cudaMemset(d, 1, n);
    float best = 1e9;
    for (int r = 0; r < 10; r++) { cudaEventRecord(a); rd<<<pr.multiProcessorCount * 8, 512>>>(d, n / 16, o); cudaEventRecord(b); cudaEventSynchronize(b); cudaEventElapsedTime(&ms, a, b); if (ms < best) best = ms; }
    printf("VRAM read: %.1f GB/s\n", n / best / 1e6);
    // small-buffer (L2 resident) read
    best = 1e9; size_t s = 16 << 20;
    for (int r = 0; r < 50; r++) { cudaEventRecord(a); rd<<<pr.multiProcessorCount * 8, 512>>>(d, s / 16, o); cudaEventRecord(b); cudaEventSynchronize(b); cudaEventElapsedTime(&ms, a, b); if (ms < best) best = ms; }
    printf("16MB (L2-ish) read: %.1f GB/s\n", s / best / 1e6);
    size_t hn = (size_t)1 << 30; void *h; CK(cudaHostAlloc(&h, hn, cudaHostAllocMapped)); memset(h, 2, hn);
    best = 1e9; for (int r = 0; r < 5; r++) { cudaEventRecord(a); cudaMemcpy(d, h, hn, cudaMemcpyHostToDevice); cudaEventRecord(b); cudaEventSynchronize(b); cudaEventElapsedTime(&ms, a, b); if (ms < best) best = ms; }
    printf("H2D pinned: %.1f GB/s\n", hn / best / 1e6);
    best = 1e9; for (int r = 0; r < 5; r++) { cudaEventRecord(a); cudaMemcpy(h, d, hn, cudaMemcpyDeviceToHost); cudaEventRecord(b); cudaEventSynchronize(b); cudaEventElapsedTime(&ms, a, b); if (ms < best) best = ms; }
    printf("D2H pinned: %.1f GB/s\n", hn / best / 1e6);
    int4 *hd; CK(cudaHostGetDevicePointer((void **)&hd, h, 0));
    best = 1e9; for (int r = 0; r < 5; r++) { cudaEventRecord(a); rd<<<pr.multiProcessorCount * 8, 512>>>(hd, hn / 16, o); cudaEventRecord(b); cudaEventSynchronize(b); cudaEventElapsedTime(&ms, a, b); if (ms < best) best = ms; }
    printf("zero-copy read of host memory from kernel: %.1f GB/s\n", hn / best / 1e6);
    // round trip: H2D 8 KB + kernel + D2H 8 KB, synchronized (models one GPU<->CPU handoff per layer)
    float *hs, *ds; CK(cudaHostAlloc((void **)&hs, 8192, 0)); CK(cudaMalloc(&ds, 8192)); cudaStream_t st; cudaStreamCreate(&st);
    for (int w = 0; w < 100; w++) { cudaMemcpyAsync(ds, hs, 8192, cudaMemcpyHostToDevice, st); tiny<<<1, 32, 0, st>>>(ds); cudaMemcpyAsync(hs, ds, 8192, cudaMemcpyDeviceToHost, st); cudaStreamSynchronize(st); }
    cudaEventRecord(a); int it = 2000;
    for (int w = 0; w < it; w++) { cudaMemcpyAsync(ds, hs, 8192, cudaMemcpyHostToDevice, st); tiny<<<1, 32, 0, st>>>(ds); cudaMemcpyAsync(hs, ds, 8192, cudaMemcpyDeviceToHost, st); cudaStreamSynchronize(st); }
    cudaEventRecord(b); cudaEventSynchronize(b); cudaEventElapsedTime(&ms, a, b);
    printf("round trip 8KB H2D+kernel+D2H+sync: %.1f us\n", ms * 1000 / it);
    // kernel launch overhead
    cudaEventRecord(a); for (int w = 0; w < 10000; w++) tiny<<<1, 32, 0, st>>>(ds); cudaEventRecord(b); cudaEventSynchronize(b); cudaEventElapsedTime(&ms, a, b);
    printf("back-to-back tiny kernel: %.2f us each\n", ms * 1000 / 10000);
    return 0;
}
