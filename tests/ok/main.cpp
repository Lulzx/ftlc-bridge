#include <atomic>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include "types.h"
__import("kit.mm");
long other_upper(const char*, char*, long);
static int failures;
#define CHECK(x) ((x) ? void() : void((std::printf("line %d: %s\n", __LINE__, #x), ++failures)))
static int add(int i, void* user) { return i + *static_cast<int*>(user); }
static std::atomic<long> bad{0}, calls{0};
static int churn(int i, void*) {
    thread_local std::string kept;
    kept.clear();
    for (int j = 0; j < 3000; ++j) kept += char('a' + i % 26);
    for (char c : kept) bad += c != 'a' + i % 26;
    return int(++calls);
}
int main() {
    char out[32];
    CHECK(upper("h\u00e9llo", out, 32) == 5 && !std::strcmp(out, "H\u00c9LLO"));
    CHECK(other_upper("abc", out, 32) == 3 && !std::strcmp(out, "ABC"));
    CHECK(upper("too long", out, 2) == -1);
    CHECK(mix(1, 2.5f, 3.25, 200, true, 1LL << 40) == 1099511628082.75);
    CHECK(many(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11) == 36 + 900 + 10000 + 110000);
    Vec2 p = swap({1, 2}, {'\2', 30, 0.5f});
    CHECK(p.x == 2.5 && p.y == 33);
    CHECK(flip(kOn) == kOff && flip(kOff) == kOn);
    int base = 10;
    CHECK(each(3, add, &base) == 33);
    CHECK(each(3, nullptr, nullptr) == 0);
    CHECK(each(3, [](int i, void*) { return i * i; }, nullptr) == 5);
    on_threads(400, churn, nullptr);
    std::thread([] {}).join();
    on_threads(400, churn, nullptr);
    CHECK(calls == 800 && bad == 0);
    Opaque* list = list_new();
    list_add(list, "a"), list_add(list, "b");
    CHECK(list_size(list) == 2);
    list_free(list);
    float v[4] = {1, 2, 3, 4};
    CHECK(sum4(v) == 10);
    CHECK(caught() == 1);
    CHECK(narrow(-1, 255, -2, 65535) == -7);
    CHECK(widest(4000000000u, ~0ul, -5) == 65535);
    CHECK(odd(true, 3) && !odd(false, 3) && !odd(true, 2));
    CHECK(turn(kMinus) == kPlus && turn(kPlus) == kMinus);
    float quarter = 0.25f;
    CHECK(halves(1.5f, 2.25, &quarter) == 4);
    CHECK(nine(1, 2, 3, 4, 5, 6, 7, 8, 9) == 126);
    CHECK(!std::strcmp(skip("abc", 2), "c"));
    CHECK(same(nullptr) == nullptr);
    std::puts(failures ? "FAILED" : "ok");
    return failures != 0;
}
