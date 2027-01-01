#pragma once
struct Affine { float scale; int shift; double bias; };
struct Point { float x, y; int id; };
namespace geo { struct Box { Point from, to; unsigned char tag[4]; }; }
enum Op { kAdd, kMul = 5 };
