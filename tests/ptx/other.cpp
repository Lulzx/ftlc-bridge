__import("../../examples/cuda/saxpy.ptx");
void other() { gpu::buffer<float> x(4), y(4); saxpy(gpu::grid(1), gpu::block(4), 1, x, y, 4); gpu::synchronize(); }
