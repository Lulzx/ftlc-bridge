#!/bin/bash
# Usage: tests/run.sh <ftlc-with-the-plugin>. Needs Apple clang; the LLVM test needs llvm-config on the PATH, the CUDA test CuMetal.
set -uo pipefail
ftlc=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
cd "$(dirname "$0")" || exit 2
work=$(mktemp -d) failures=0
trap 'rm -rf "$work"' EXIT
export FTLC_BRIDGE_CACHE=$work/cache
unset FTLC_BRIDGE_OUT
pass() { echo "ok    $1"; }
fail() { echo "FAIL  $1"; [ $# -lt 2 ] || printf '%s\n' "$2" | head -20; failures=$((failures + 1)); }

for o in -O0 -O3; do
    if log=$("$ftlc" $o -Wall -Wextra ok/main.cpp ok/other.cpp -o "$work/ok" 2>&1 && "$work/ok" 2>&1) && [ "$log" = ok ]
    then pass "calls $o"; else fail "calls $o" "$log"; fi
done

while IFS='|' read -r name want source; do
    mkdir -p "$work/$name"
    printf '%s\n' "$source" | tr '@' '\n' > "$work/$name/bad.mm"
    printf '__import("bad.mm");\nint main() {}\n' > "$work/$name/main.cpp"
    log=$("$ftlc" "$work/$name/main.cpp" -o "$work/$name/out" 2>&1); code=$?
    if [ $code = 1 ] && [[ $log == *"$want"* ]] && [ ! -e "$work/$name/out" ]; then pass "refuses $name"
    else fail "refuses $name (exit $code)" "$log"; fi
done < refusals.txt
log=$("$ftlc" "$work/clang/main.cpp" -o "$work/x" 2>&1)
[[ $log == *"bad.mm:2:12: error: clang:"* ]] && pass "clang error position" || fail "clang error position" "$log"

# Numbers and pointers in registers are passed directly; structs, and parameters on the stack, in a block.
trace=$("$ftlc" --plugin-trace ok/main.cpp ok/other.cpp -o "$work/trace" 2>&1)
for f in upper each narrow widest odd flip halves skip list_size caught; do
    grep -q "_${f}_direct\"" <<< "$trace" && pass "direct $f" || fail "direct $f"; done
for f in swap many nine; do grep -q "_${f}\"" <<< "$trace" && pass "block $f" || fail "block $f"; done

# Structs that the two compilers see differently: name|expected error, empty if it builds|FTLC's|clang's|parameter.
while IFS='|' read -r name want ours theirs param; do
    d="$work/layout-$name"; mkdir "$d"
    printf '#ifdef __clang__\n%s\n#else\n%s\n#endif\n' "$theirs" "$ours" > "$d/s.h"
    printf '#include "s.h"\nBRIDGE int f(%s) { return 5; }\n' "$param" > "$d/f.mm"
    printf '#include "s.h"\n__import("f.mm");\nint main() { return f({}) != 5; }\n' > "$d/main.cpp"
    log=$("$ftlc" "$d/main.cpp" -o "$d/out" 2>&1 && "$d/out" 2>&1); code=$?
    if [ -z "$want" ]; then [ $code = 0 ] && pass "layout $name" || fail "layout $name (exit $code)" "$log"
    elif [ $code = 1 ] && [[ $log == *"$want"* ]] && [ ! -e "$d/out" ]; then pass "layout $name"
    else fail "layout $name (exit $code)" "$log"; fi
done < layouts.txt

# A changed header, an unchanged rebuild, and a spy in place of clang to count compiles.
mkdir "$work/c" && cd "$work/c" || exit 2
printf '#!/bin/sh\necho x >> "%s/count"\nexec /usr/bin/clang++ "$@"\n' "$work" > spy && chmod +x spy
echo '#define VALUE 1' > value.h
printf '#include "value.h"\nBRIDGE int value() { return VALUE; }\n' > v.mm
printf '#include <cstdio>\n__import("v.mm");\nint main() { std::printf("%%d", value()); }\n' > main.cpp
build() { FTLC_BRIDGE_CXX=$work/c/spy "$ftlc" main.cpp -o v && ./v; }
a=$(build) b=$(build) n1=$(wc -l < "$work/count"); sleep 0.01
echo '#define VALUE 22' > value.h
c=$(build) n2=$(wc -l < "$work/count")
[ "$a$b$c" = 1122 ] && [ $((n1)) = 1 ] && [ $((n2)) = 2 ] && pass "cache" || fail "cache" "values $a $b $c, compiles $n1 $n2"

# A program compiled before a header changed keeps the library it was compiled with, and the old header hits again.
echo '#define VALUE 1' > value.h; build > /dev/null; cp v before; n1=$(wc -l < "$work/count")
echo '#define VALUE 22' > value.h; c=$(build) n2=$(wc -l < "$work/count")
[ "$(./before)$c" = 122 ] && [ $((n1)) = 2 ] && [ $((n2)) = 2 ] && pass "old program" || fail "old program" "$(./before) $c, compiles $n1 $n2"

# A header of the same size with its old modification time.
touch -r value.h stamp; echo '#define VALUE 33' > value.h; touch -r stamp value.h
c=$(build); [ "$c" = 33 ] && pass "kept time" || fail "kept time" "$c"

# FTLC's own cache must not hide a changed header.
outer() { FTLC_NOCACHE=0 FTLC_CACHE_DIR=$work/outer "$ftlc" --cache main.cpp -o v && ./v; }
a=$(outer); echo '#define VALUE 44' > value.h; b=$(outer)
[ "$a$b" = 3344 ] && pass "ftlc --cache" || fail "ftlc --cache" "$a $b"
echo '#define VALUE 22' > value.h

# Macros of the imported file do not reach the generated code.
mkdir "$work/macros"
printf '#define V 5\n#define R 1\n#define A 2\n#define T 3\n#define U 4\n#define p 6\n#define enter 7\nBRIDGE int f(int x) { return x + V + p; }\n' > "$work/macros/f.mm"
printf '#define V 5\n#define T 3\n#define A 2\n__import("f.mm");\nint main() { return f(1) != 12; }\n' > "$work/macros/main.cpp"
log=$("$ftlc" "$work/macros/main.cpp" -o "$work/macros/out" 2>&1 && "$work/macros/out" 2>&1) && pass "macros" || fail "macros" "$log"

# A program shipped with its library works after both are moved.
FTLC_BRIDGE_OUT=$work/c/dist "$ftlc" main.cpp -o dist/v 2>&1 || { mkdir -p dist; FTLC_BRIDGE_OUT=$work/c/dist "$ftlc" main.cpp -o dist/v; }
mv dist "$work/moved" && rm -rf "$work/cache"
[ "$("$work/moved/v" 2>&1)" = 22 ] && pass "relocatable" || fail "relocatable"
cd - > /dev/null || exit 2

if command -v llvm-config > /dev/null; then
    if log=$("$ftlc" ../examples/llvm/main.cpp -o "$work/llvm" 2>&1 && "$work/llvm"); then pass "llvm"; else fail "llvm" "$log"; fi
else echo "SKIP  llvm (no llvm-config on the PATH)"; fi
# Launches with wrong arguments do not compile. CuMetal is not needed for this.
while IFS='|' read -r name want call; do
    printf '__import("%s/ptx/kernels.ptx");\n__import("%s/ptx/saxpy.ptx");\nint main() {\n' "$PWD" "$PWD" > "$work/launch.cpp"
    printf 'gpu::grid g(1); gpu::block b(4); gpu::buffer<float> f(4); gpu::buffer<int> i(4);\n%s\n}\n' "$call" >> "$work/launch.cpp"
    log=$("$ftlc" "$work/launch.cpp" -o "$work/launch" 2>&1); code=$?
    [ $code = 1 ] && [[ $log == *"$want"* ]] && pass "ptx refuses $name" || fail "ptx refuses $name (exit $code)" "$log"
done < ptx/refusals.txt
echo "no kernels" > "$work/none.ptx"; printf '__import("none.ptx");\nint main() {}\n' > "$work/none.cpp"
log=$("$ftlc" "$work/none.cpp" -o "$work/none" 2>&1); [[ $log == *"no kernel to import"* ]] && pass "ptx without kernels" || fail "ptx without kernels" "$log"

cumetal=/opt/homebrew/opt/cumetal
if [ -e $cumetal/lib/libcumetal.dylib ]; then
    log=$("$ftlc" ../examples/cuda/main.cpp -o "$work/cuda" 2>&1 && CUMETAL_TRACE_GPU=1 "$work/cuda" 2>&1); code=$?
    [ $code = 0 ] && [[ $log == *"1998.5"* ]] && grep -q "device=apple_gpu .*launch_success=true" <<< "$log" \
        && pass "cuda" || fail "cuda (exit $code)" "$log"
    for o in -O0 -O3; do
        log=$("$ftlc" $o -Wall -Wextra ptx/main.cpp ptx/other.cpp -o "$work/ptx" 2>&1 && "$work/ptx" 2>&1)
        [ "$log" = ok ] && pass "ptx $o" || fail "ptx $o" "$log"; done
    mkdir "$work/badptx"
    printf '.version 7.0\n.target sm_80\n.address_size 64\n.visible .entry k() { garbage; }\n' > "$work/badptx/k.ptx"
    printf '#include <cstdio>\n__import("k.ptx");\nint main() { try { k(gpu::grid(1), gpu::block(1)); }\n' > "$work/badptx/main.cpp"
    printf 'catch (const gpu::error& e) { std::puts(e.what()); return 3; } }\n' >> "$work/badptx/main.cpp"
    log=$("$ftlc" "$work/badptx/main.cpp" -o "$work/badcuda" 2>&1 && "$work/badcuda" 2>&1); code=$?
    [ $code = 3 ] && [[ $log == *"CUDA_ERROR_INVALID_PTX"* ]] && pass "ptx error" || fail "ptx error (exit $code)" "$log"
    for o in -O0 -O3; do
        log=$("$ftlc" $o -Wall -Wextra cu/main.cpp -o "$work/cu" 2>&1 && "$work/cu" 2>&1)
        [ "$log" = ok ] && pass "cu $o" || fail "cu $o" "$log"; done

    # Structs that the program and the kernels see differently.
    while IFS='|' read -r name want changed call; do
        rm -rf "$work/c u"; cp -R cu "$work/c u"; d="$work/c u"
        old=$(grep "^${changed%% \{*} {" cu/shared.h)
        while IFS= read -r line; do [ -n "$changed" ] && [ "$line" = "$old" ] && echo "$changed" || echo "$line"; done < cu/shared.h > "$d/mine.h"
        printf '#include "mine.h"\n__import("kernels.cu");\nint main() { gpu::grid g(1); gpu::block b(4); gpu::buffer<float> f(4);\n%s }\n' "$call" > "$d/main.cpp"
        log=$("$ftlc" "$d/main.cpp" -o "$work/culayout" 2>&1); code=$?
        [ $code = 1 ] && [[ $log == *"$want"* ]] && pass "cu layout $name" || fail "cu layout $name (exit $code)" "$log"
    done < cu/layouts.txt

    # An unchanged rebuild runs no cumetalc; a change in an included file, however it is included, runs it once.
    mkdir -p "$work/cuc/inc" && cd "$work/cuc" || exit 2
    printf '#!/bin/sh\necho x >> "%s/cucount"\nexec %s/bin/cumetalc "$@"\n' "$work" "$cumetal" > spy && chmod +x spy
    echo '#include <b.h>' > a.h; echo '#define VALUE 1' > inc/b.h
    printf '// bridge: -Iinc\n#include <cuda_runtime.h>\n#include "a.h"\n__global__ void k(int* p) { *p = VALUE; }\n' > k.cu
    printf '#include <cstdio>\n__import("k.cu");\nint main() { gpu::buffer<int> b(1); k(gpu::grid(1), gpu::block(1), b); std::printf("%%d", b.read()[0]); }\n' > main.cpp
    build() { FTLC_BRIDGE_CUMETALC=$work/cuc/spy "$ftlc" main.cpp -o k 2>&1 && ./k; }
    a=$(build) b=$(build) n1=$(wc -l < "$work/cucount"); touch -r inc/b.h stamp; echo '#define VALUE 2' > inc/b.h; touch -r stamp inc/b.h
    c=$(build) n2=$(wc -l < "$work/cucount"); echo '#define VALUE 1' > inc/b.h; d=$(build) n3=$(wc -l < "$work/cucount")
    [ "$a$b$c$d" = 1121 ] && [ $((n1)) = 1 ] && [ $((n2)) = 2 ] && [ $((n3)) = 2 ] && pass "cu cache" || fail "cu cache" "$a $b $c $d, compiles $n1 $n2 $n3"
    # Builds share a wrapper script in the cache; a damaged one is replaced.
    echo '#define VALUE 3' > inc/b.h; a=$(FTLC_BRIDGE_CACHE=$work/cuw build)
    for f in "$work"/cuw/clang-*.sh; do echo 'exit 9' > "$f"; done
    echo '#define VALUE 4' > inc/b.h; b=$(FTLC_BRIDGE_CACHE=$work/cuw build)
    [ "$a$b" = 34 ] && pass "cu wrapper script" || fail "cu wrapper script" "$a $b"
    printf '#include <cuda_runtime.h>\n__global__ void k(int* p) {\n  *p = oops;\n}\n' > k.cu; log=$(build)
    [[ $log == *"k.cu:3:8: error:"*oops* ]] && pass "cu error position" || fail "cu error position" "$log"
    printf '// bridge: -Xcompiler\n__global__ void k() {}\n' > k.cu; log=$(build)
    [[ $log == *"is not a flag a CUDA file may give"* ]] && pass "cu refuses flags" || fail "cu refuses flags" "$log"
    printf '#include <cuda_runtime.h>\n__device__ int f() { return 1; }\n' > k.cu; log=$(build)
    [[ $log == *"no __global__ function"* ]] && pass "cu without kernels" || fail "cu without kernels" "$log"
    log=$(FTLC_BRIDGE_CUMETALC=/nonexistent/cumetalc "$ftlc" main.cpp -o k 2>&1)
    [[ $log == *"no cumetalc at /nonexistent"* ]] && pass "cu without cumetalc" || fail "cu without cumetalc" "$log"
    cd - > /dev/null || exit 2
else echo "SKIP  cuda (no CuMetal: brew install lulzx/tap/cumetal)"; fi
if log=$("$ftlc" ../examples/appkit/main.cpp -o "$work/appkit" 2>&1); then pass "appkit example builds"; else fail "appkit example builds" "$log"; fi
[ $failures = 0 ] && echo "all passed" || { echo "$failures failed"; exit 1; }
