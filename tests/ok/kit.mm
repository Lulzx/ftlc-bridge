// bridge: -framework Foundation
#import <Foundation/Foundation.h>
#include "types.h"
#include <stdexcept>
struct Opaque { NSMutableArray* items; };
// BRIDGE in a comment, and "BRIDGE" in a string, are not functions.
static NSString* note = @"BRIDGE int nope(int) {";
BRIDGE long upper(const char* text, char* out, long size) {
    @autoreleasepool {
        NSString* s = [[NSString stringWithUTF8String:text] uppercaseString];
        return [s getCString:out maxLength:size encoding:NSUTF8StringEncoding] ? (long)s.length : -1;
    }
}
BRIDGE double mix(int a, float b, double c, unsigned char d, bool e, long long f) { return a + b + c + d + (e ? 100 : 0) + f; }
BRIDGE int many(int a, int b, int c, int d, int e, int f, int g, int h, short i, int j, char k) {
    return a + b + c + d + e + f + g + h + i * 100 + j * 1000 + k * 10000;
}
BRIDGE Vec2 swap(Vec2 p, Mixed m) noexcept { return {p.y + m.weight, p.x + m.id + m.tag}; }
BRIDGE Mode flip(Mode m) { return m == kOn ? kOff : kOn; }
BRIDGE int each(int n, int (*visit)(int, void*), void* user) {
    int t = 0;
    for (int i = 0; visit && i < n; ++i) t += visit(i, user);
    return t;
}
BRIDGE void on_threads(int n, Visit visit, void* user) {
    dispatch_apply(n, dispatch_get_global_queue(0, 0), ^(size_t i) { visit((int)i, user); });
}
BRIDGE Opaque* list_new() { return new Opaque{[NSMutableArray new]}; }
BRIDGE void list_add(Opaque* list, const char* s) { [list->items addObject:@(s)]; }
BRIDGE unsigned long list_size(const Opaque* list) { return list->items.count; }
BRIDGE void list_free(Opaque* list) { delete list; }
BRIDGE float sum4(const float v[4]) { return v[0] + v[1] + v[2] + v[3]; }
BRIDGE int caught(void) {
    @try { [@[] objectAtIndex:3]; } @catch (NSException* e) { return [e.name isEqualToString:NSRangeException] ? 1 : 2; }
    try { throw std::runtime_error("x"); } catch (const std::exception&) { return 3; }
    return 0;
}
BRIDGE signed char narrow(signed char a, unsigned char b, short c, unsigned short d) { return a == -1 && b == 255 && c == -2 && d == 65535 ? -7 : 1; }
BRIDGE unsigned short widest(unsigned a, unsigned long b, long long c) { return a == 4000000000u && b == ~0ul && c == -5 ? 65535 : 1; }
BRIDGE bool odd(bool b, int n) { return b && (n & 1); }
BRIDGE Small turn(Small s) { return s == kMinus ? kPlus : kMinus; }
BRIDGE float halves(float a, double b, const float* c) noexcept { return a + b + *c; }
BRIDGE double nine(double a, double b, double c, double d, double e, double f, double g, double h, float i) { return a + b + c + d + e + f + g + h + i * 10; }
BRIDGE const char* skip(const char* s, unsigned long n) { return s + n; }
BRIDGE Visit same(Visit v) { return v; }
