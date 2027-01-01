// A CUDA kernel on the Apple GPU, from a program that FTLC compiled:
//   brew install lulzx/tap/cumetal
//   ftlc-bridge -I/opt/homebrew/opt/cumetal/include main.cpp -o main && ./main
#include <cstdio>
#include <vector>
#include <cuda.h>
__import("gpu.bridge.cpp");

static const char saxpy_ptx[] = {
#embed "saxpy.ptx"
    , 0};

int main() {
    unsigned n = 1000;  // not a multiple of the group size: the kernel checks its index
    std::vector<float> x(n), y(n), result(n);
    for (unsigned i = 0; i < n; ++i) x[i] = float(i), y[i] = 0.5f;

    CUfunction saxpy = gpu_kernel(saxpy_ptx, "saxpy");
    CUdeviceptr gx = gpu_upload(x.data(), n * sizeof(float)), gy = gpu_upload(y.data(), n * sizeof(float));
    float a = 2;
    void* arguments[] = {&a, &gx, &gy, &n};
    gpu_run(saxpy, (n + 255) / 256, 256, arguments);
    gpu_download(result.data(), gy, n * sizeof(float));
    if (int e = gpu_error()) return std::printf("CUDA error %d\n", e), 1;
    gpu_free(gx), gpu_free(gy);

    for (unsigned i = 0; i < n; ++i)
        if (result[i] != a * x[i] + y[i]) return std::printf("wrong: result[%u] = %g\n", i, result[i]), 1;
    std::printf("2 * %g + 0.5 = %g, and %u more, computed on the GPU\n", x[n - 1], result[n - 1], n - 1);
}
