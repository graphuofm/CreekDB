#!/usr/bin/env bash
# Lays out the files of the deb and rpm:  stage.sh <build dir> <stage root>
#   /opt/creekdb/bin/creekdb, /opt/creekdb/lib/libcreekdb.so, /opt/creekdb/include/creekdb/*.h, /usr/bin/creekdb
# libcudf and the CUDA libraries are not in any distribution, so the whole runtime closure
# is bundled in /opt/creekdb/lib and every file finds the others through $ORIGIN. Only glibc and
# libcuda.so.1, which comes with the NVIDIA driver and must match it, stay outside.
set -euo pipefail
BUILD=$(cd "$1" && pwd)
STAGE=$2
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../../.." && pwd)
BIND_ENV=${CREEKDB_BIND_ENV:-${CREEKDB_CONDA_ROOT:-$HOME/miniforge3}/envs/creekdb-bind}
PATCHELF=$(command -v patchelf || echo "$BIND_ENV/bin/patchelf")
SHELL_BIN=$BUILD/tools/shell/creekdb
for f in "$SHELL_BIN" "$BUILD/libcreekdb.so" "$PATCHELF"; do
    [ -x "$f" ] || { echo "missing $f (scripts/build.sh creekdb_shell)" >&2; exit 1; }
done
# No cache entry: the project default, sm_70 and newer.
if grep -qE '^CMAKE_CUDA_ARCHITECTURES:' "$BUILD/CMakeCache.txt" &&
    ! grep -qE '^CMAKE_CUDA_ARCHITECTURES:[A-Z]+=(release|.*70)' "$BUILD/CMakeCache.txt"; then
    echo "warning: $BUILD does not target sm_70 (CUDA_ARCH=release): the package runs only on the GPUs it was built for" >&2
fi

rm -rf "$STAGE"
PREFIX=$STAGE/opt/creekdb
mkdir -p "$PREFIX/bin" "$PREFIX/lib" "$PREFIX/include" "$STAGE/usr/bin"
cp "$SHELL_BIN" "$PREFIX/bin/creekdb"
cp "$BUILD/libcreekdb.so" "$PREFIX/lib/libcreekdb.so"
cp -r "$ROOT/include/creekdb" "$PREFIX/include/creekdb"
ln -s ../../opt/creekdb/bin/creekdb "$STAGE/usr/bin/creekdb"

# The plug-ins (src/plugins/loader.h: cuVS, the connectors) next to libcreekdb, where it looks. Not the cuGraph
# one (a build with CREEKDB_BUILD_CUGRAPH has it): only the comparison tests use it.
PLUGINS=()
for f in "$BUILD"/libcreekdb_*.so; do
    [ "$(basename "$f")" = libcreekdb_cugraph.so ] || PLUGINS+=("$f")
done
cp "${PLUGINS[@]}" "$PREFIX/lib/"
# The closure, by SONAME, as the loader resolves it here: of the shell and of the plug-ins.
SYSTEM='^(linux-vdso\.so\.1|ld-linux-x86-64\.so\.2|libc\.so\.6|libm\.so\.6|libdl\.so\.2|libpthread\.so\.0|librt\.so\.1|libresolv\.so\.2|libutil\.so\.1|libcuda\.so\.1)$'
closure=$(ldd "$SHELL_BIN" "${PLUGINS[@]}" | grep -v ':$' | sort -u)
if grep -q 'not found' <<<"$closure"; then
    grep 'not found' <<<"$closure" >&2
    exit 1
fi
awk '$2 == "=>" { print $1, $3 }' <<<"$closure" | while read -r soname path; do
    if [[ $soname =~ $SYSTEM || $soname == libcreekdb.so ]]; then
        continue
    fi
    cp -L "$path" "$PREFIX/lib/$soname"
done

# Loaded at run time, so ldd does not list them: NVRTC's builtins (expression JIT) and cuFile (which
# libcudf's kvikio may load for Parquet files; CreekDB itself no longer calls it). The symbolic links
# are the SONAMEs.
nvrtc=$(awk '$1 ~ /^libnvrtc\.so/ { print $3 }' <<<"$closure")
kvikio=$(awk '$1 == "libkvikio.so" { print $3 }' <<<"$closure")
for f in "$(dirname "$nvrtc")"/libnvrtc-builtins.so.* "$(dirname "$kvikio")"/libcufile.so.* "$(dirname "$kvikio")"/libcufile_rdma.so.*; do
    [ -L "$f" ] && cp -L "$f" "$PREFIX/lib/$(basename "$f")"
done
for required in "$PREFIX"/lib/libnvrtc-builtins.so.*; do
    [ -f "$required" ] || { echo "libnvrtc-builtins was not found next to $nvrtc" >&2; exit 1; }
done

# Point everything at the bundle.
chmod u+w "$PREFIX"/lib/* "$PREFIX/bin/creekdb"
"$PATCHELF" --set-rpath '$ORIGIN/../lib' "$PREFIX/bin/creekdb"
for lib in "$PREFIX"/lib/*; do
    "$PATCHELF" --set-rpath '$ORIGIN' "$lib"
done
echo "stage: $(du -sh "$STAGE" | cut -f1), $(ls "$PREFIX/lib" | wc -l) libraries in /opt/creekdb/lib"
