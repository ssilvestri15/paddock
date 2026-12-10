// Bandwidth that streaming experts to the GPU would get: host to device from pinned and from pageable memory,
// and a CPU memcpy from ordinary memory into pinned memory (the staging cost when weights are not pinned).
//   nvcc -O3 -arch=sm_89 pcie.cu -o pcie.exe && pcie.exe [MiB]
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <cuda_runtime.h>

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
#define CK(x) do { cudaError_t r_ = (x); if (r_ != cudaSuccess) { printf("%s: %s\n", #x, cudaGetErrorString(r_)); return 1; } } while (0)

int main(int argc, char **argv) {
    const size_t mib = argc > 1 ? (size_t)atoi(argv[1]) : 512, n = mib << 20;
    void *pin, *dev, *page = malloc(n);
    CK(cudaHostAlloc(&pin, n, cudaHostAllocDefault));
    CK(cudaMalloc(&dev, n));
    memset(page, 1, n); memset(pin, 1, n);
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    float ms;
    for (int pass = 0; pass < 2; pass++) {               // first pass warms up
        double best_pin = 0, best_page = 0;
        for (int r = 0; r < 5; r++) {
            cudaEventRecord(a); cudaMemcpyAsync(dev, pin, n, cudaMemcpyHostToDevice); cudaEventRecord(b); cudaEventSynchronize(b);
            cudaEventElapsedTime(&ms, a, b); if (n / (ms / 1e3) / 1e9 > best_pin) best_pin = n / (ms / 1e3) / 1e9;
            cudaEventRecord(a); cudaMemcpy(dev, page, n, cudaMemcpyHostToDevice); cudaEventRecord(b); cudaEventSynchronize(b);
            cudaEventElapsedTime(&ms, a, b); if (n / (ms / 1e3) / 1e9 > best_page) best_page = n / (ms / 1e3) / 1e9;
        }
        double best_cpy = 0;
        for (int r = 0; r < 5; r++) {
            double t = now(); memcpy(pin, page, n); t = now() - t;
            if (n / t / 1e9 > best_cpy) best_cpy = n / t / 1e9;
        }
        if (pass) printf("H2D da memoria bloccata: %.1f GB/s\nH2D da memoria normale: %.1f GB/s\nmemcpy RAM->bloccata (1 thread): %.1f GB/s\n",
                         best_pin, best_page, best_cpy);
    }
    cudaDeviceProp p; cudaGetDeviceProperties(&p, 0);
    printf("GPU: %s, %d SM, %.1f GB\n", p.name, p.multiProcessorCount, p.totalGlobalMem / 1e9);
    return 0;
}
