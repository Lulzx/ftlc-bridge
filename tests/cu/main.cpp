#include <cstdio>
#include "shared.h"
__import("kernels.cu");
#define CHECK(x) if (!(x)) return std::printf("line %d\n", __LINE__), 1
int main() {
    gpu::grid one(1);
    gpu::block all(64);
    std::vector<float> x(64);
    std::vector<int> n(64);
    for (int i = 0; i < 64; ++i) x[i] = float(i), n[i] = i;
    gpu::buffer in(x), out(x);
    gpu::buffer ints(n);
    gpu::buffer<int> total(1);
    affine(one, all, in, out, Affine{2, 3, 0.5}, 64);
    CHECK(out.read()[63] == 63 * 4 + 3.5f);
    sum(one, all, ints, total);
    CHECK(total.read()[0] == 2016);
    math::apply(one, all, ints, kMul, -2, true);
    CHECK(ints.read()[9] == -18);
    math::apply(one, all, ints, kAdd, 1, false);
    CHECK(ints.read()[9] == -18);
    fill(one, all, ints, 4);
    CHECK(ints.read()[63] == 4);
    fill_float_3(one, all, out, 1.5f);
    CHECK(out.read()[63] == 4.5f);
    std::vector<Point> points(64, Point{1, 2, 3});
    geo::Box box{{1, 2, 40}, {3, 4, 5}, {6, 7, 8, 9}};
    gpu::buffer some(points);
    gpu::buffer boxes(std::vector<geo::Box>{box});
    move(one, all, some, boxes, box);
    CHECK(some.read()[63].x == 5 && some.read()[63].y == 2 && some.read()[63].id == 49);
    seven(one, gpu::block(1), total);
    CHECK(total.read()[0] == 7);
    std::puts("ok");
}
