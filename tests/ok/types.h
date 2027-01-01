#pragma once
struct Vec2 { double x, y; };
struct Mixed { char tag; int id; float weight; };
typedef int (*Visit)(int, void*);
enum Mode { kOff, kOn = 7 };
struct Opaque;
enum Small : signed char { kMinus = -3, kPlus = 3 };
