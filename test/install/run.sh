#!/usr/bin/env bash
# The test of AP-07. See CMakeLists.txt here.
set -euo pipefail
BUILD=$1 CONSUMER=$2 CC=$3 CXX=$4 CMAKE=$5 PREFIX_PATH=$6 VERSION=$7
WORK=$(mktemp -d "${TMPDIR:-/tmp}/creekdb_install_test.XXXXXX")
trap 'rm -rf "$WORK"' EXIT
export PATH="$(dirname "$CMAKE"):$PATH"
CREEKDB=$WORK/prefix

# The build tree has the library; installing must not rebuild anything but must bring all that is needed.
"$CMAKE" --install "$BUILD" --prefix "$CREEKDB" > "$WORK/install.log"
for f in bin/creekdb include/creekdb/creekdb.h include/creekdb/creekdb_c.h include/creekdb/version.h include/creekdb/diagnostics.h \
    lib/libcreekdb.so lib/cmake/creekdb/creekdbConfig.cmake lib/cmake/creekdb/creekdbConfigVersion.cmake lib/cmake/creekdb/creekdbTargets.cmake \
    share/doc/creekdb/CHANGELOG.md share/doc/creekdb/configuration.md share/doc/creekdb/platforms.md share/doc/creekdb/versioning.md; do
    [ -e "$CREEKDB/$f" ] || { echo "not installed: $f"; exit 1; }
done
# No path of this source or build tree in what a client reads.
if grep -rl "$(dirname "$BUILD")" "$CREEKDB/lib/cmake/creekdb" "$CREEKDB/include" 2>/dev/null; then
    echo "the package refers to the build tree"; exit 1
fi

# Security review 2026-11-17, A-1 and A-4: where the loader looks. An empty RPATH entry is the current
# directory; an absolute one is a directory of the build machine that somebody else may own.
rpathOf() {
    readelf -d "$1" | sed -n -E 's/.*\((RPATH|RUNPATH)\) +Library r(un)?path: \[(.*)\]/\3/p'
}
for built in "$BUILD/libcreekdb.so" "$BUILD/tools/shell/creekdb" "$BUILD"/tools/python/creekdb/_creekdb*.so; do
    [ -e "$built" ] || continue
    case ":$(rpathOf "$built"):" in
        *::*) echo "$built has an empty RPATH entry (the current directory): $(rpathOf "$built")"; exit 1 ;;
    esac
done
for installed in "$CREEKDB/bin/creekdb" "$CREEKDB/lib/libcreekdb.so"; do
    rpath=$(rpathOf "$installed")
    [ -n "$rpath" ] || { echo "$installed has no RPATH"; exit 1; }
    IFS=: read -ra entries <<< "$rpath"
    for entry in "${entries[@]}"; do
        case "$entry" in
            '$ORIGIN'|'$ORIGIN'/*) ;;
            *) echo "$installed: RPATH entry '$entry' is not relative to \$ORIGIN ($rpath)"; exit 1 ;;
        esac
    done
    case ":$rpath:" in
        *::*) echo "$installed has an empty RPATH entry: $rpath"; exit 1 ;;
    esac
done
# The installed tree does not point at the build env any more: libcudf and the rest come from the
# loader's path, as for anyone who installs it.
IFS=';' read -ra prefixes <<< "$PREFIX_PATH"
for prefix in "${prefixes[@]}"; do
    export LD_LIBRARY_PATH="$prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
done

# The installed shell works, and finds the installed library.
"$CREEKDB/bin/creekdb" --version | grep -q "creekdb $VERSION" || { echo "wrong version from the shell"; exit 1; }
usesInstalled() {
    ldd "$1" | grep libcreekdb | grep -q "$CREEKDB/" || { ldd "$1" | grep libcreekdb; echo "$1 does not use the installed library"; exit 1; }
}
usesInstalled "$CREEKDB/bin/creekdb"
"$CREEKDB/bin/creekdb" --gpu-memory 1GiB --mode csv -c "RETURN 40 + 2 AS answer" | grep -q '^42$' \
    || { echo "the installed shell gives a wrong answer"; exit 1; }

# The external project: its own directory, nothing from this tree on its include or library paths.
cp -r "$CONSUMER" "$WORK/consumer"
"$CMAKE" -S "$WORK/consumer" -B "$WORK/out" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_COMPILER="$CC" -DCMAKE_CXX_COMPILER="$CXX" \
    -DCMAKE_PREFIX_PATH="$CREEKDB;$PREFIX_PATH" -DCREEKDB_EXPECTED_VERSION="$VERSION"
"$CMAKE" --build "$WORK/out"
for program in consumer_cpp consumer_c; do
    if readelf -d "$WORK/out/$program" | grep -E "RPATH|RUNPATH" | grep -q "$(dirname "$BUILD")"; then
        echo "$program would load the library of the build tree"; exit 1
    fi
    usesInstalled "$WORK/out/$program"
    "$WORK/out/$program"
done

# A project in C only.
cp -r "$CONSUMER/../consumer_c" "$WORK/consumer_c"
cp "$CONSUMER/consumer.c" "$WORK/consumer_c/"
"$CMAKE" -S "$WORK/consumer_c" -B "$WORK/out_c" -G Ninja -DCMAKE_C_COMPILER="$CC" -DCMAKE_PREFIX_PATH="$CREEKDB;$PREFIX_PATH"
"$CMAKE" --build "$WORK/out_c"
usesInstalled "$WORK/out_c/consumer_only_c"
"$WORK/out_c/consumer_only_c"

# A version the package does not satisfy is refused.
if "$CMAKE" -S "$WORK/consumer" -B "$WORK/out2" -G Ninja -DCMAKE_C_COMPILER="$CC" -DCMAKE_CXX_COMPILER="$CXX" \
    -DCMAKE_PREFIX_PATH="$CREEKDB;$PREFIX_PATH" -DCREEKDB_REQUIRE_VERSION=99.0 > "$WORK/refused.log" 2>&1; then
    echo "find_package(creekdb 99.0) succeeded"; exit 1
fi
grep -q "99.0" "$WORK/refused.log" || { cat "$WORK/refused.log"; echo "no message about the version"; exit 1; }
echo "install test ok"
