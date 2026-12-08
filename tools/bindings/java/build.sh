#!/usr/bin/env bash
# Compiles the Java binding and its JNI library:  build.sh <output dir>
# Gives <output dir>/classes, /test-classes and /libcreekdb_jni.so. Uses JAVA_HOME (or the javac on PATH),
# CREEKDB_INCLUDE_DIR and CREEKDB_LIB_DIR (default: the deb / rpm layout under /opt/creekdb). mvn package gives
# the jar without the native library.
set -euo pipefail
OUT=$1
HERE=$(cd "$(dirname "$0")" && pwd)
JAVA_HOME=${JAVA_HOME:-$(dirname "$(dirname "$(readlink -f "$(command -v javac)")")")}
CREEKDB_INCLUDE_DIR=${CREEKDB_INCLUDE_DIR:-/opt/creekdb/include}
CREEKDB_LIB_DIR=${CREEKDB_LIB_DIR:-/opt/creekdb/lib}
mkdir -p "$OUT/classes" "$OUT/test-classes"
"$JAVA_HOME/bin/javac" -Xlint:all -Werror --release 17 -d "$OUT/classes" $(find "$HERE/src/main/java" -name '*.java')
cp -r "$HERE/src/main/resources/." "$OUT/classes/"
"$JAVA_HOME/bin/javac" --release 17 -cp "$OUT/classes" -d "$OUT/test-classes" $(find "$HERE/src/test/java" -name '*.java')
"${CXX:-g++}" -std=c++17 -O2 -fPIC -shared -Wall -Wextra \
    -I"$JAVA_HOME/include" -I"$JAVA_HOME/include/linux" -I"$CREEKDB_INCLUDE_DIR" \
    "$HERE/src/main/cpp/creekdb_jni.cpp" -L"$CREEKDB_LIB_DIR" -lcreekdb -Wl,-rpath,"$CREEKDB_LIB_DIR" \
    -o "$OUT/libcreekdb_jni.so"
