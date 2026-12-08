#!/usr/bin/env bash
# Compiles the Swift binding and its driver test with swiftc:  build.sh <output dir>
# Gives <output dir>/libCreekdb.so, Creekdb.swiftmodule and driver_test. Uses CREEKDB_INCLUDE_DIR and CREEKDB_LIB_DIR
# (default: the deb / rpm layout under /opt/creekdb) and the swiftc on PATH.
set -euo pipefail
OUT=$1
HERE=$(cd "$(dirname "$0")" && pwd)
CREEKDB_INCLUDE_DIR=${CREEKDB_INCLUDE_DIR:-/opt/creekdb/include}
CREEKDB_LIB_DIR=${CREEKDB_LIB_DIR:-/opt/creekdb/lib}
mkdir -p "$OUT"
C_FLAGS=(-Xcc "-I$CREEKDB_INCLUDE_DIR" -I "$HERE/Sources/CCreekdb")
LINK_FLAGS=(-L "$CREEKDB_LIB_DIR" -lcreekdb -Xlinker -rpath -Xlinker "$CREEKDB_LIB_DIR")
swiftc -O -emit-library -emit-module -module-name Creekdb -emit-module-path "$OUT/Creekdb.swiftmodule" \
    "${C_FLAGS[@]}" "${LINK_FLAGS[@]}" "$HERE/Sources/Creekdb/Creekdb.swift" -o "$OUT/libCreekdb.so"
swiftc -O -module-name CreekdbDriverTest -I "$OUT" -L "$OUT" -lCreekdb "${C_FLAGS[@]}" "${LINK_FLAGS[@]}" \
    -Xlinker -rpath -Xlinker "$OUT" -parse-as-library "$HERE/Sources/CreekdbDriverTest/DriverTest.swift" -o "$OUT/driver_test"
