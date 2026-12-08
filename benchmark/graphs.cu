// Launch cost: 800 small dependent kernels per "token", plain stream vs CUDA graph replay.
#include <cstdio>
#include <cuda_runtime.h>
__global__ void k(float *d) { int i = blockIdx.x * blockDim.x + threadIdx.x; d[i] = d[i] * 0.999f + 1.f; }
int main() {
    float *d; cudaMalloc(&d, 24 * 256 * 4); cudaStream_t s; cudaStreamCreate(&s);
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b); float ms; const int N = 800, R = 50;
    for (int w = 0; w < N; w++) k<<<24, 256, 0, s>>>(d);
    cudaStreamSynchronize(s);
    cudaEventRecord(a, s); for (int r = 0; r < R; r++) for (int w = 0; w < N; w++) k<<<24, 256, 0, s>>>(d);
    cudaEventRecord(b, s); cudaEventSynchronize(b); cudaEventElapsedTime(&ms, a, b);
    printf("stream: %d kernels = %.3f ms/token (%.2f us each)\n", N, ms / R, ms / R / N * 1000);
    cudaGraph_t g; cudaGraphExec_t ge;
    cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal); for (int w = 0; w < N; w++) k<<<24, 256, 0, s>>>(d); cudaStreamEndCapture(s, &g);
    cudaGraphInstantiate(&ge, g, 0); cudaGraphLaunch(ge, s); cudaStreamSynchronize(s);
    cudaEventRecord(a, s); for (int r = 0; r < R; r++) cudaGraphLaunch(ge, s);
    cudaEventRecord(b, s); cudaEventSynchronize(b); cudaEventElapsedTime(&ms, a, b);
    printf("graph:  %d kernels = %.3f ms/token (%.2f us each)\n", N, ms / R, ms / R / N * 1000);
    return 0;
}
