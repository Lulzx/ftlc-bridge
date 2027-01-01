// bridge: -I/opt/homebrew/opt/cumetal/include -L/opt/homebrew/opt/cumetal/lib -lcumetal
// A few calls of the CUDA driver API, which CuMetal (brew install lulzx/tap/cumetal) runs on the Apple GPU.
// A failed call is kept for gpu_error; the calls after it do nothing.
#include <cuda.h>

static CUresult status = CUDA_SUCCESS;
static bool ok(CUresult r) { return (status = r) == CUDA_SUCCESS; }

BRIDGE int gpu_error(void) { return status; }

// Compiles a kernel from PTX text that ends with a zero byte.
BRIDGE CUfunction gpu_kernel(const char* ptx, const char* name) {
    static CUcontext context;
    CUdevice device;
    CUmodule module;
    CUfunction kernel = nullptr;
    if (status != CUDA_SUCCESS) return nullptr;
    if (!context && !(ok(cuInit(0)) && ok(cuDeviceGet(&device, 0)) && ok(cuCtxCreate(&context, 0, device)))) return nullptr;
    return ok(cuModuleLoadData(&module, ptx)) && ok(cuModuleGetFunction(&kernel, module, name)) ? kernel : nullptr;
}

// Copies `bytes` bytes to new GPU memory.
BRIDGE CUdeviceptr gpu_upload(const void* data, unsigned long bytes) {
    CUdeviceptr p = 0;
    if (status == CUDA_SUCCESS && ok(cuMemAlloc(&p, bytes))) ok(cuMemcpyHtoD(p, data, bytes));
    return p;
}

// `arguments` points to the address of each kernel argument, as for cuLaunchKernel.
BRIDGE void gpu_run(CUfunction kernel, unsigned groups, unsigned threads, void** arguments) {
    if (status == CUDA_SUCCESS) ok(cuLaunchKernel(kernel, groups, 1, 1, threads, 1, 1, 0, nullptr, arguments, nullptr));
}

// Waits for the kernels, then copies back.
BRIDGE void gpu_download(void* data, CUdeviceptr from, unsigned long bytes) {
    if (status == CUDA_SUCCESS && ok(cuCtxSynchronize())) ok(cuMemcpyDtoH(data, from, bytes));
}

BRIDGE void gpu_free(CUdeviceptr p) { cuMemFree(p); }
