#include <cstdio>
#include <thread>
__import("saxpy.ptx");
__import("kernels.ptx");
struct Affine { float scale; int shift; double bias; };
void other();
#define CHECK(x) if (!(x)) return std::printf("line %d\n", __LINE__), 1
int main() {
    std::vector<float> x(600); for (int i = 0; i < 600; ++i) x[i] = i;
    gpu::buffer in(x); gpu::buffer<float> out(600);
    affine(gpu::grid(3), gpu::block(200), in, out, Affine{2, 3, 0.5}, 600u);
    auto r = out.read(); for (int i = 0; i < 600; ++i) CHECK(r[i] == 2 * x[i] + 3.5f);
    std::vector<int> v(64, 5); gpu::buffer a(v), b(v), c(v);
    add(gpu::grid(1), gpu::block(64), a, b, c, v.size());
    CHECK(c.read()[63] == 10);
    small(gpu::grid(1), gpu::block(1), -3, 200, true, c);
    auto s = c.read(); CHECK(s[0] == -3 && s[1] == 200 && s[2] == 1);
    std::thread([&] { fill(gpu::grid(1), gpu::block(64), c); gpu::synchronize(); }).join();
    CHECK(c.read()[40] == 7);
    auto moved = std::move(c); CHECK(moved.read()[3] == 7 && c.size() == 0);
    n::inner(gpu::grid(1), gpu::block(64), moved, 9.7); CHECK(moved.read()[5] == 9);
    int patch[] = {41, 42}, tail[3] = {};
    moved.write(patch, 2, 62);
    moved.read(tail, 3, 61);
    CHECK(tail[0] == 9 && tail[1] == 41 && tail[2] == 42);
    CHECK(moved.read()[0] == 9);
    moved.write(nullptr, 0, 64);
    moved.read(nullptr, 0, 64);
    try { moved.write(patch, 2, 63); return 1; } catch (const std::out_of_range&) {}
    try { moved.read(tail, ~0UL, 1); return 1; } catch (const std::out_of_range&) {}
    try { moved.read(tail, 0, ~0UL); return 1; } catch (const std::out_of_range&) {}
    try { gpu::buffer<int> huge(~0UL / sizeof(int) + 1); return 1; } catch (const std::length_error&) {}
    other();
    std::puts("ok");
}
