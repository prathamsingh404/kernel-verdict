// Tiny diagnostic controls. Fault variants are only run inside Compute Sanitizer.
// Keep all accesses within the allocated storage, even the misaligned read.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>

#define CHECK(call) do { cudaError_t status = (call); if (status != cudaSuccess) { \
    fprintf(stderr, "%s failed: %s\n", #call, cudaGetErrorString(status)); return 5; } } while (0)

__global__ void control(int* out, const int* in, int fault) {
    __shared__ volatile int scratch[32];
    const int t = threadIdx.x;
    scratch[t] = t;
    if (fault != 3) __syncthreads();
    int value = scratch[(t + 1) % 32];
    if (fault == 1 && t == 0) {
        value += *reinterpret_cast<const int*>(reinterpret_cast<const char*>(in) + 1);
    } else {
        value += in[t];
    }
    if (fault == 4 && t <= 16) __syncwarp(0xffffu);
    out[t] = value;
}

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    const char* modes[] = {"clean", "memcheck", "initcheck", "racecheck", "synccheck"};
    int mode = 0;
    while (mode < 5 && strcmp(modes[mode], argv[1]) != 0) ++mode;
    if (mode == 5) return 3;
    int *input, *output, host[32];
    CHECK(cudaMalloc(&input, sizeof(host)));
    CHECK(cudaMalloc(&output, sizeof(host)));
    if (mode != 2) CHECK(cudaMemset(input, 0, sizeof(host)));
    control<<<1, 32>>>(output, input, mode);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemcpy(host, output, sizeof(host), cudaMemcpyDeviceToHost));
    CHECK(cudaFree(output));
    CHECK(cudaFree(input));
    if (mode == 0) {
        for (int i = 0; i < 32; ++i)
            if (host[i] != (i + 1) % 32) return 6;
    }
    printf("control completed %s\n", modes[mode]);
    return 0;
}
