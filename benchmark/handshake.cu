// GPU<->CPU handshake latency without driver syncs: a persistent kernel and a CPU thread ping-pong
// through pinned mapped host memory, moving a 2048-float vector each way (the MoE input/output per layer).
// nvcc -O3 -arch=sm_89 handshake.cu -o handshake
#include <cstdio>
#include <cuda.h>
#include <cuda_runtime.h>
#include <chrono>
#include <atomic>
#include <thread>

struct Box { volatile unsigned seq_to_cpu; volatile unsigned seq_to_gpu; float to_cpu[2048]; float to_gpu[2048]; };

__global__ void pingpong(Box *b, int iters, float *dev) {
    // one block of 256 threads: write vector to host, publish seq, spin until CPU answers, read reply.
    for (int it = 1; it <= iters; it++) {
        for (int i = threadIdx.x; i < 2048; i += blockDim.x) b->to_cpu[i] = dev[i] + it;
        __threadfence_system();
        __syncthreads();
        if (threadIdx.x == 0) b->seq_to_cpu = it;
        if (threadIdx.x == 0) while (b->seq_to_gpu != (unsigned)it) { }
        __syncthreads();
        __threadfence_system();
        for (int i = threadIdx.x; i < 2048; i += blockDim.x) dev[i] = b->to_gpu[i] * 0.5f;
        __syncthreads();
    }
}

int main() {
    int v = 0; CUdevice d; cuInit(0); cuDeviceGet(&d, 0);
    cuDeviceGetAttribute(&v, CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_MEM_OPS_V1, d); printf("stream mem ops (wait/write value): %d\n", v);
    cuDeviceGetAttribute(&v, CU_DEVICE_ATTRIBUTE_CAN_USE_HOST_POINTER_FOR_REGISTERED_MEM, d); printf("host ptr for registered mem: %d\n", v);
    cuDeviceGetAttribute(&v, CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS, d); printf("pageable memory access (HMM): %d\n", v);
    cuDeviceGetAttribute(&v, CU_DEVICE_ATTRIBUTE_CONCURRENT_MANAGED_ACCESS, d); printf("concurrent managed access: %d\n", v);
    Box *h; cudaHostAlloc((void **)&h, sizeof(Box), cudaHostAllocMapped); h->seq_to_cpu = 0; h->seq_to_gpu = 0;
    Box *hd; cudaHostGetDevicePointer((void **)&hd, h, 0);
    float *dev; cudaMalloc(&dev, 2048 * 4); cudaMemset(dev, 0, 2048 * 4);
    const int iters = 4000;
    std::thread cpu([&] {
        for (int it = 1; it <= iters; it++) {
            while (h->seq_to_cpu != (unsigned)it) { }
            std::atomic_thread_fence(std::memory_order_acquire);
            for (int i = 0; i < 2048; i++) h->to_gpu[i] = h->to_cpu[i] + 1.0f; // stand-in for expert math
            std::atomic_thread_fence(std::memory_order_release);
            h->seq_to_gpu = it;
        }
    });
    auto t0 = std::chrono::steady_clock::now();
    pingpong<<<1, 256>>>(hd, iters, dev);
    cudaError_t e = cudaDeviceSynchronize();
    auto t1 = std::chrono::steady_clock::now();
    cpu.join();
    double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    printf("status=%s  round trip with 8KB each way: %.2f us  (x40 layers = %.2f ms/token)\n", cudaGetErrorString(e), us / iters, us / iters * 40 / 1000);
    return 0;
}
