// Standalone smoke test. No Python packages or hard-coded GPU properties.
#include <cuda_runtime.h>
#include <cstdio>
#define CHECK(call) do { auto err = (call); if (err != cudaSuccess) { \
  fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(err)); return 1; } } while (0)

__global__ void increment(int *value) { *value += 1; }

int main() {
    cudaDeviceProp props{};
    CHECK(cudaGetDeviceProperties(&props, 0));
    int *device, value = 41;
    CHECK(cudaMalloc(&device, sizeof(value)));
    CHECK(cudaMemcpy(device, &value, sizeof(value), cudaMemcpyHostToDevice));
    increment<<<1, 1>>>(device);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemcpy(&value, device, sizeof(value), cudaMemcpyDeviceToHost));
    CHECK(cudaFree(device));
    printf("%s sm_%d%d SMs=%d maxThreads=%d shared=%zu result=%d\n",
           props.name, props.major, props.minor, props.multiProcessorCount,
           props.maxThreadsPerBlock, props.sharedMemPerBlockOptin, value);
    return value == 42 ? 0 : 2;
}
