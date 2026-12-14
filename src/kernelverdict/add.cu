#include <cuda_runtime.h>

__global__ void add(const float *x, const float *y, float *out,
                    int n, int rs, int cs) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y;
    if (i < n) {
        int at = j * rs + i * cs;
        out[j * n + i] = x[at] + y[at];
    }
}

extern "C" int launch(float *out, const float *x, const float *y,
                      int m, int n, int rs, int cs, int threads, cudaStream_t stream) {
    dim3 grid((n + threads - 1) / threads, m);
    add<<<grid, threads, 0, stream>>>(x, y, out, n, rs, cs);
    return cudaGetLastError();
}
