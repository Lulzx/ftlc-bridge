// bridge: -Iinclude -DSEVEN=7
#include <cuda_runtime.h>
#include <cstdio>
#include "shared.h"
#include <block.h>
__device__ float twice(float v) { return v * 2; }
__global__ void affine(const float* in, float* out, Affine a, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = twice(in[i]) * a.scale + a.shift + (float)a.bias;
}
__global__ void sum(const int* in, int* out) {
    __shared__ int s[BLOCK];
    s[threadIdx.x] = in[threadIdx.x];
    __syncthreads();
    for (int d = BLOCK / 2; d; d /= 2) {
        if (threadIdx.x < d) s[threadIdx.x] += s[threadIdx.x + d];
        __syncthreads();
    }
    if (threadIdx.x == 0) *out = s[0];
}
template <class T, int N> __global__ void fill(T* p, T v) { p[threadIdx.x] = v * N; }
template __global__ void fill<int, 1>(int*, int);
template __global__ void fill<float, 2>(float*, float);
template __global__ void fill<float, 3>(float*, float);
namespace math { __global__ void apply(int* p, Op op, short by, bool on) { if (on) p[threadIdx.x] = op == kMul ? p[threadIdx.x] * by : p[threadIdx.x] + by; } }
__global__ void move(Point* p, const geo::Box* b, geo::Box c) { int i = threadIdx.x; p[i].x += b->to.y; p[i].id = c.from.id + b->tag[3]; }
__global__ void seven(int* p) { *p = SEVEN; }
// The host code of a CUDA program is not used.
int main() { int* p; cudaMalloc(&p, 4); seven<<<1, 1>>>(p); std::printf("host\n"); }
