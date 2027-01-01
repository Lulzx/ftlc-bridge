#pragma once
struct Affine { float scale; int shift; double bias; };
enum Op { kAdd, kMul = 5 };
