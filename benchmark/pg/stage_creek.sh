#!/usr/bin/env bash
# Copies a built creek extension (creek.so, control/SQL) and the libcreekdb it loads into the private
# extension tree, so a benchmark run is not affected by later rebuilds.
#
#   stage_creek.sh [creek build dir] [ext tree]
#     default build dir: $CREEK_BUILD or ../creek/build/release beside this checkout; for a build of
#                        this checkout pass build/release
#     default ext tree:  <repo>/build/pgext   -> lib/creek.so, lib/libcreekdb.so.0.1, share/extension/creek*
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
SRC=${1:-${CREEK_BUILD:-$REPO/../creek/build/release}}
EXT=${2:-$REPO/build/pgext}
[ -f "$SRC/pg/lib/creek.so" ] || { echo "no $SRC/pg/lib/creek.so (build creek: cmake -DCREEKDB_BUILD_PG=ON; scripts/build.sh creek)"; exit 1; }
LIB=$(readlink -f "$SRC/libcreekdb.so")
[ -f "$LIB" ] || { echo "no libcreekdb.so in $SRC"; exit 1; }
mkdir -p "$EXT/lib" "$EXT/share/extension"
cp "$SRC/pg/lib/creek.so" "$EXT/lib/"
cp "$SRC"/pg/share/extension/creek* "$EXT/share/extension/"
cp "$LIB" "$EXT/lib/libcreekdb.so.0.1"
echo "creek staged from $SRC into $EXT ($(git -C "$SRC/../.." rev-parse --short HEAD 2>/dev/null || echo '?'))"
