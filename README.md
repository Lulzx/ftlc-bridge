# ftlc-bridge

Import CUDA kernels, Apple frameworks and native C++ libraries into [FTLC](https://rysana.com/ftlc) programs, and run the
CUDA kernels on your Mac's GPU.

```cpp
// saxpy.cu
#include <cuda_runtime.h>

__global__ void saxpy(float a, const float* x, float* y, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a * x[i] + y[i];
}
```

```cpp
// main.cpp
#include <cstdio>
#include <vector>
__import("saxpy.cu");

int main() {
    std::vector<float> x(1000, 3), y(1000, 1);
    gpu::buffer gx(x), gy(y);                                // copies in GPU memory
    saxpy(gpu::grid(4), gpu::block(256), 2, gx, gy, 1000);   // returns before the kernel has finished
    std::vector<float> result = gy.read();                   // waits for it
    std::printf("%g\n", result[999]);                        // 7
}
```

```sh
./ftlc-bridge main.cpp -o main && ./main
```

There is no Metal shader to write, no kernel to look up and no argument array to fill in. `saxpy` is an ordinary typed
function: passing `x` instead of `gx`, or a buffer of `int`, is a compile error.

| Import | Compiled by | Gives you |
|---|---|---|
| `__import("kernels.cu")` | [CuMetal](https://github.com/Lulzx/cuda-metal) | a function that launches each `__global__` kernel |
| `__import("kernels.ptx")` | nothing at build time | the same, from PTX text |
| `__import("window.mm")` | Apple clang | the file's exported Objective-C++ functions, which can use Apple's frameworks |
| `__import("llvm.bridge.cpp")` | Apple clang | the file's exported C++ functions, which can use prebuilt libraries |

FTLC itself compiles none of these on macOS. The results are cached, so editing `main.cpp` does not compile the imported
files again. For the program above, on an M4 Pro:

| After an edit to | Build | Build and run | The same as one CUDA file, with `cumetalc`: build | Build and run |
|---|---:|---:|---:|---:|
| `main.cpp` | 15 ms | 514 ms | 570 ms | 1005 ms |
| `saxpy.cu` | 140 ms | 676 ms | 570 ms | 1030 ms |

These are medians of 12 edits. Most of the run is the start of a new program and the compilation of its Metal shader.
How fast the kernel itself runs is up to CuMetal and the same in both.

## Install

Needs macOS on Apple silicon, Xcode's command line tools, and FTLC 0.6.0.

```sh
git clone https://github.com/Lulzx/ftlc-bridge && cd ftlc-bridge
scripts/build.sh                  # downloads FTLC's source, checks its SHA-256, writes ./ftlc-bridge
brew install lulzx/tap/cumetal    # for CUDA and PTX imports only
tests/run.sh ./ftlc-bridge
```

FTLC plugins are compiled into the compiler, so `./ftlc-bridge` is a complete FTLC and is used in place of `ftlc`.

Examples: [`examples/cuda`](examples/cuda) runs a CUDA kernel, [`examples/appkit`](examples/appkit) opens a window with
callbacks into the FTLC program, and [`examples/llvm`](examples/llvm) runs LLVM's optimizer on a piece of IR.

## CUDA kernels

CuMetal's `cumetalc` compiles the device code of a `.cu` file to PTX. That is cached until the file, a file it includes
or CuMetal changes. Host code in the file is not used. `// bridge: -Iinclude -DN=4` in the file adds flags; only `-I` and
`-D` are accepted.

CuMetal turns the PTX into a Metal shader when the program first launches a kernel. The first launch therefore takes
longer, and errors in a `.ptx` file show only then. Errors in a `.cu` file are reported at their line when you compile.

- **Memory.** `gpu::buffer<T>` owns GPU memory. `gy.read()` waits for pending kernels and returns the whole buffer
  as a vector. To copy a range, use `read(data, count, offset)` or `write(data, count, offset)`. Both count and
  offset are in elements. The offset defaults to zero and applies to the GPU buffer. For example,
  `float last; gy.read(&last, 1, 999);` copies just the last result in the example above.
  `gpu::synchronize()` waits for all kernels without copying anything.
- **Errors.** A failed CUDA call throws `gpu::error`. A transfer outside the buffer throws `std::out_of_range`.
  A buffer whose byte count would overflow throws `std::length_error`.
- **Types.** Parameters have their C++ types. A struct whose fields the `.cu` file lays out differently is a compile
  error, also in a buffer. Structs in a `.ptx` file, and instances of struct templates, are compared by size only.
- **Kernels without a C++ name** (`extern "C"`, or `saxpy` instead of `_Z5saxpyfPKfPfj` in PTX) keep only the sizes:
  pointers are not told from 64-bit integers, nor what a pointer points to.
- **Templates.** Instances of a kernel template are overloads. Those with the same parameters have their template
  arguments in the name: `fill<float, 2>` is `fill_float_2`.
- **Not supported:** streams, textures, surfaces and global variables. Beyond that, a kernel works if CuMetal supports
  what it uses: see its [known gaps](https://github.com/Lulzx/cuda-metal/blob/main/docs/known-gaps.md).

## Objective-C++ and C++ libraries

```objc
// window.mm
// bridge: -framework Foundation
#import <Foundation/Foundation.h>
BRIDGE long upper(const char* text, char* out, long size) {
    NSString* s = [@(text) uppercaseString];
    return [s getCString:out maxLength:size encoding:NSUTF8StringEncoding] ? (long)s.length : -1;
}
```

```cpp
// main.cpp
#include <cstdio>
__import("window.mm");
int main() {
    char out[32];
    upper("hello", out, sizeof out);
    std::puts(out);  // HELLO
}
```

A bridge file ends in `.mm` (Objective-C++ with ARC) or `.bridge.cpp` (C++). Clang builds it into a dylib, as C++20 at `-O2`. In it:

- `BRIDGE` before a function definition at file scope exports the function.
- `// bridge: <flags>` adds clang flags: `-framework`, `-I`, `-D`, `-L`, `-l`, `-std=` and similar.
- `// bridge-config: llvm-config --cxxflags --ldflags --libs core` adds the flags that a `*-config` program prints.

Flags that could make clang load or run other code (`-fplugin`, `-Xclang`, `-B`) are refused. A bridge file can still
make `*-config` programs from your `PATH` run while compiling, so treat files you did not write as you would a build
script.

Parameters and results can be numbers, enums, pointers, structs that are trivially copyable and standard-layout, and
function pointers. FTLC functions passed as callbacks can be called on any thread. For a struct, include one header with
its definition in both files.

Refused with an error: `std::` types and references in a signature, overloads, templates, default arguments and variadic
functions. FTLC's standard library lays its types out differently from Apple's, so pass a pointer and a length instead.

## Limits

- **It does not make FTLC produce dylibs.** The output is still an executable. A plugin cannot change FTLC's linker.
- **It is not Objective-C++ in FTLC.** Clang compiles the `.mm` file, at clang's speed. The result is cached and rebuilt
  when the file, its flags, the toolchain or the contents of a header it includes change. A built dylib is never
  replaced, so programs compiled earlier keep theirs (a dylib copied to `FTLC_BRIDGE_OUT` is replaced).
- FTLC's own `--cache` does not keep programs that import a bridge file or a `.cu` file.
- Each call crosses a library boundary and is not inlined. Numbers, enums and pointers are passed in registers, up to
  eight of each kind; a signature with a struct or more parameters goes through a block in memory, which is slower.
- A function pointer inside a struct, or passed as `void*`, is not converted: use a function pointer parameter.
- Do not let memory from one side be freed by the other, and do not pass `FILE*` across: there are two C libraries.
- A C++ or Objective-C exception that leaves a `BRIDGE` function ends the program.
- Structs in a signature, also behind a pointer, are compared when the program is compiled: a field that has another
  offset, size or kind of type in the other compiler is an error. Not compared: fields whose names differ, bit-field
  positions, enum values, structs that a field points to, and the parameters of callbacks.
- To use a struct as an opaque handle, only declare it (`struct Window;`) in the FTLC file.
- The plugin uses FTLC's `import_module` attribute, which FTLC does not document for macOS, and an experimental plugin
  API. It is pinned to one FTLC version for that reason.

## Shipping a program

By default the program loads its dylibs from `~/.cache/ftlc-bridge`, which suits development only. To ship it, put
them next to the executable:

```sh
FTLC_BRIDGE_OUT=dist ./ftlc-bridge main.cpp -o dist/main
```

This covers `.mm` and `.bridge.cpp` files. A program with CUDA kernels also needs CuMetal on the user's Mac: it loads
`/opt/homebrew/opt/cumetal/lib/libcumetal.dylib`, or the path in `FTLC_BRIDGE_CUMETAL` when you compiled it.

| Variable | Meaning |
|---|---|
| `FTLC_BRIDGE_OUT` | copy the dylibs here; the program looks for them in its own directory |
| `FTLC_BRIDGE_CACHE` | cache directory (default `~/.cache/ftlc-bridge`) |
| `FTLC_BRIDGE_CUMETALC` | CuMetal's compiler (default `/opt/homebrew/opt/cumetal/bin/cumetalc`) |
| `FTLC_BRIDGE_CUMETAL` | CuMetal's library, which the program loads |
| `FTLC_BRIDGE_CXX` | clang to use (default `/usr/bin/clang++`) |

## Alternatives

These forks change the compiler itself: [rabbitpp](https://github.com/theojcw-source/rabbitpp) compiles Objective-C++
natively, and [jwmcglynn/ftlc](https://github.com/jwmcglynn/ftlc) links dylibs and frameworks. Upstream tracks the subject
in [#346](https://github.com/rysana-os/ftlc/issues/346) and [#861](https://github.com/rysana-os/ftlc/issues/861).

For NVIDIA GPUs on x86-64 Linux, FTLC 0.6.0 has a CUDA compiler of its own, `ftlc-cuda`. It does not run on macOS.

## License

MIT. Not affiliated with Rysana.
