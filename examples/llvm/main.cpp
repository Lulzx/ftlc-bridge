#include <cstdio>
#include <string>
#include <vector>
__import("ir.bridge.cpp");
int main() {
    std::string ir = "define i32 @f(i32 %x) {\n  %a = add i32 %x, 20\n  %b = add i32 %a, 22\n  ret i32 %b\n}\n";
    std::vector<char> out(1 << 16);
    long n = optimize_ir(ir.data(), long(ir.size()), out.data(), long(out.size()));
    if (n < 0) return 1;
    std::fputs(out.data(), stdout);
    return std::string(out.data()).find("add i32 %x, 42") == std::string::npos;
}
