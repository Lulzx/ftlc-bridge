#!/bin/bash
# Builds ./ftlc-bridge: FTLC with the bridge plugin and the plugins FTLC ships.
# Needs an installed ftlc (FTLC, the PATH, or ~/.ftlc/bin) of the version below.
set -euo pipefail
version=0.5.11
sha256=c3a8dedc0b24bfb62fa6a3dd051933301ee5fe2f2c17b2afc8ecb06fd8217325
[ "$(uname -sm)" = "Darwin arm64" ] || { echo "build.sh: macOS on Apple silicon only" >&2; exit 1; }
ftlc=$(command -v "${FTLC:-ftlc}" || command -v "$HOME/.ftlc/bin/ftlc") || {
    echo "build.sh: no ftlc: install it (https://rysana.com/ftlc) or set FTLC" >&2; exit 1; }
found=$("$ftlc" --version | awk 'NR == 1 { print $2 }')
[ "$found" = "$version" ] || { echo "build.sh: needs ftlc $version, found $found (ftlc upgrade $version)" >&2; exit 1; }
cd "$(dirname "$0")/.."
mkdir -p build
tar=build/ftlc-$version-src.tar.gz src=build/ftlc-$version
if [ ! -f "$tar" ]; then
    curl -fsSL --proto =https -o "$tar.part" "https://rysana.com/ftlc/releases/$version/ftlc-$version-src.tar.gz"
    mv "$tar.part" "$tar"
fi
echo "$sha256  $tar" | shasum -a 256 -c - > /dev/null || { echo "build.sh: $tar has the wrong SHA-256: remove it and retry" >&2; exit 1; }
[ -d "$src" ] || { mkdir "$src.part" && tar -xzf "$tar" -C "$src.part" --strip-components 1 && mv "$src.part" "$src"; }
mkdir -p "$src/plugins/bridge"
cp src/bridge.cpp src/cuda.cpp "$src/plugins/bridge/"
printf '#include "%s"\n' data/json.cpp data/csv.cpp data/toml.cpp sql/sql.cpp regex/re.cpp si/si.cpp soa/soa.cpp \
    layout/layout.cpp bridge/bridge.cpp bridge/cuda.cpp > "$src/plugins/ftlc_plugins.inc"
FTLC=$ftlc sh "$src/plugins/build.sh"
cp "$src/ftlc-plugins" ftlc-bridge
echo "built ./ftlc-bridge"
