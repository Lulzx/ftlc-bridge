#!/bin/bash
# Usage: tests/run.sh <ftlc-with-the-plugin>. Needs Apple clang; the LLVM test needs llvm-config on the PATH.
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

# A struct the two compilers see differently stops the program instead of passing garbage.
mkdir "$work/layout"
printf 'struct S { int a;\n#ifdef __clang__\nint b[4];\n#endif\n};\n' > "$work/layout/s.h"
printf '#include "s.h"\nBRIDGE int f(S s) { return s.a; }\n' > "$work/layout/f.mm"
printf '#include "s.h"\n__import("f.mm");\nint main() { return f({1}); }\n' > "$work/layout/main.cpp"
log=$("$ftlc" "$work/layout/main.cpp" -o "$work/layout/out" 2>&1 && "$work/layout/out" 2>&1); code=$?
[ $code = 134 ] && [[ $log == *"lay out its arguments differently"* ]] && pass "layout guard" || fail "layout guard (exit $code)" "$log"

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

# A program shipped with its library works after both are moved.
FTLC_BRIDGE_OUT=$work/c/dist "$ftlc" main.cpp -o dist/v 2>&1 || { mkdir -p dist; FTLC_BRIDGE_OUT=$work/c/dist "$ftlc" main.cpp -o dist/v; }
mv dist "$work/moved" && rm -rf "$work/cache"
[ "$("$work/moved/v" 2>&1)" = 22 ] && pass "relocatable" || fail "relocatable"
cd - > /dev/null || exit 2

if command -v llvm-config > /dev/null; then
    if log=$("$ftlc" ../examples/llvm/main.cpp -o "$work/llvm" 2>&1 && "$work/llvm"); then pass "llvm"; else fail "llvm" "$log"; fi
else echo "SKIP  llvm (no llvm-config on the PATH)"; fi
if log=$("$ftlc" ../examples/appkit/main.cpp -o "$work/appkit" 2>&1); then pass "appkit example builds"; else fail "appkit example builds" "$log"; fi
[ $failures = 0 ] && echo "all passed" || { echo "$failures failed"; exit 1; }
