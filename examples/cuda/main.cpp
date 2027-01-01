// A CUDA kernel on the Apple GPU, from a program that FTLC compiled:
//   brew install lulzx/tap/cumetal
//   ftlc-bridge main.cpp -o main && ./main
#include <cstdio>
#include <vector>
__import("saxpy.ptx");

int main() {
    unsigned n = 1000;  // not a multiple of the block size: the kernel checks its index
    std::vector<float> x(n), y(n, 0.5f);
    for (unsigned i = 0; i < n; ++i) x[i] = float(i);

    gpu::buffer gx(x), gy(y);
    saxpy(gpu::grid((n + 255) / 256), gpu::block(256), 2, gx, gy, n);
    std::vector<float> result = gy.read();

    for (unsigned i = 0; i < n; ++i)
        if (result[i] != 2 * x[i] + y[i]) return std::printf("wrong: result[%u] = %g\n", i, result[i]), 1;
    std::printf("2 * %g + 0.5 = %g, and %u more, computed on the GPU\n", x[n - 1], result[n - 1], n - 1);
}
