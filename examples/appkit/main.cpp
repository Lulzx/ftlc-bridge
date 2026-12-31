#include <print>
__import("window.mm");
int main() {
    int seconds = 0;
    show_window("Built with FTLC", 480, 320, [](void* n) { std::println("{} s", ++*static_cast<int*>(n)); }, &seconds);
}
