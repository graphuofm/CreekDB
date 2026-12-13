#!/usr/bin/env bash
# AP-18: builds the pip wheel in conda env creekdb-py: dist/creekdb-<version>-cp312-*-manylinux_*.whl.
#
# The wheel holds libcreekdb, its plug-ins and the Python package; a second wheel, creekdb_connectors, the connector
# plug-ins (creekdb[connectors]). RAPIDS' libraries stay out: the wheel depends on RAPIDS'
# own wheels, so that a process with cudf-cu12 has one libcudf. What is not RAPIDS (libcurl, DuckDB, libpq,
# NVRTC, ...) auditwheel copies in under private names. The CUDA driver is the system's.
# Nothing is uploaded.    JOBS=8 tools/python/build_wheel.sh
# Build directory: build/wheel (SKBUILD_BUILD_DIR overrides it).
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
ENV=${CREEKDB_CONDA_ROOT:-$HOME/miniforge3}/envs/creekdb-py
if [ ! -x "$ENV/bin/python" ]; then
    echo "conda env creekdb-py is missing: mamba env create -f tools/python/environment.yml" >&2
    exit 1
fi
export PATH=$ENV/bin:$PATH
export CCACHE_BASEDIR=${CCACHE_BASEDIR:-$(dirname "$ROOT")} CCACHE_NOHASHDIR=1 CCACHE_MAXSIZE=30G
export CMAKE_BUILD_PARALLEL_LEVEL=${JOBS:-8}
CC_=$ENV/bin/x86_64-conda-linux-gnu-gcc
CXX_=$ENV/bin/x86_64-conda-linux-gnu-g++
export SKBUILD_CMAKE_ARGS="-GNinja;-DCMAKE_PREFIX_PATH=$ENV;-DCMAKE_C_COMPILER=$CC_;-DCMAKE_CXX_COMPILER=$CXX_;\
-DCMAKE_CUDA_COMPILER=$ENV/bin/nvcc;-DCMAKE_CUDA_HOST_COMPILER=$CXX_;-DCMAKE_C_COMPILER_LAUNCHER=ccache;\
-DCMAKE_CXX_COMPILER_LAUNCHER=ccache;-DCMAKE_CUDA_COMPILER_LAUNCHER=ccache;-DPython_EXECUTABLE=$ENV/bin/python;\
-DCMAKE_SHARED_LINKER_FLAGS=-L$ENV/lib;-DCMAKE_EXE_LINKER_FLAGS=-L$ENV/lib"
# CUDA_ARCH, if set, overrides the default architectures (the release list); scripts/make_release.sh passes it.
[ -z "${CUDA_ARCH:-}" ] || SKBUILD_CMAKE_ARGS="$SKBUILD_CMAKE_ARGS;-DCMAKE_CUDA_ARCHITECTURES=$CUDA_ARCH"
cd "$ROOT"
RAW=$ROOT/build/wheel-raw
rm -rf "$RAW"
python -m build --wheel --no-isolation --outdir "$RAW" .
# RAPIDS' wheels provide these, and the driver provides libcuda. NVRTC is NVIDIA's wheel, which the creekdb wheel
# depends on (pyproject.toml) and creekdb/__init__.py loads, so a private copy (59 MB) would be a second one.
EXCLUDES=()
for lib in 'libcudf*.so*' 'libcugraph*.so*' 'libcuvs*.so*' 'libkvikio*.so*' 'librmm*.so*' 'librapids_logger*.so*' \
    'libnvcomp*.so*' 'libcuda.so*' 'libucx*.so*' 'libuc[pmst]*.so*' 'libcublas*.so*' 'libcusolver*.so*' \
    'libcusparse*.so*' 'libcurand*.so*' 'libcufile*.so*' 'libcudart*.so*' 'libnvrtc*.so*' 'libnvJitLink*.so*' \
    'libraft*.so*' 'libnccl*.so*'; do
    EXCLUDES+=(--exclude "$lib")
done
# One C++ runtime for everything of ours: the build env's libstdc++ (newer than manylinux may assume of the
# system) under another name, libstdc++-creekdb.so.6. libcreekdb, the Python module, the plug-ins, and DuckDB and
# ICU of the connectors all use it; RAPIDS' libraries keep the system's libstdc++.so.6.
PRIVATE=$ROOT/build/wheel-private
rm -rf "$PRIVATE"
mkdir -p "$PRIVATE"
cp -L "$ENV/lib/libstdc++.so.6" "$PRIVATE/libstdc++-creekdb.so.6"
chmod u+w "$PRIVATE/libstdc++-creekdb.so.6"
strip --strip-debug "$PRIVATE/libstdc++-creekdb.so.6" # conda's carries its debug info: 24 MB -> about 3 MB
patchelf --set-soname libstdc++-creekdb.so.6 "$PRIVATE/libstdc++-creekdb.so.6"
for lib in libduckdb.so libicuuc.so.75 libicui18n.so.75; do
    cp -L "$ENV/lib/$lib" "$PRIVATE/$lib"
    chmod u+w "$PRIVATE/$lib"
    patchelf --replace-needed libstdc++.so.6 libstdc++-creekdb.so.6 "$PRIVATE/$lib"
done
# Two wheels: creekdb (the engine, its cuGraph / cuVS plug-ins) and creekdb_connectors (the plug-ins of LOAD duckdb,
# sqlite, postgres, httpfs, llm, which bring DuckDB, libpq, SQLite with ICU and libcurl; pip extra
# creekdb[connectors]). The raw wheel has both directories; this moves creekdb_connectors/ into a wheel of its own.
SPLIT=$ROOT/build/wheel-split
rm -rf "$SPLIT"
mkdir -p "$SPLIT/out"
python -m wheel unpack --dest "$SPLIT" "$RAW"/creekdb-*.whl
BASE=$(ls -d "$SPLIT"/creekdb-*)
VERSION=${BASE##*/creekdb-}
CONN=$SPLIT/creekdb_connectors-$VERSION
INFO=$CONN/creekdb_connectors-$VERSION.dist-info
mkdir -p "$INFO"
mv "$BASE/creekdb_connectors" "$CONN/"
touch "$CONN/creekdb_connectors/__init__.py" # a package, so that `import creekdb` finds its directory
cp "$BASE/creekdb-$VERSION.dist-info/WHEEL" "$INFO/WHEEL"
cat > "$INFO/METADATA" <<METADATA
Metadata-Version: 2.1
Name: creekdb-connectors
Version: $VERSION
Summary: creekdb connector plug-ins: ATTACH DuckDB, SQLite and PostgreSQL databases, httpfs, llm
Requires-Python: >=3.12
Requires-Dist: creekdb==$VERSION
METADATA
: > "$INFO/RECORD"
# wheel pack writes RECORD anew from the files.
python -m wheel pack --dest-dir "$SPLIT/out" "$BASE"
python -m wheel pack --dest-dir "$SPLIT/out" "$CONN"
rm -f "$ROOT"/dist/creekdb-*.whl "$ROOT"/dist/creekdb_connectors-*.whl
LD_LIBRARY_PATH=$ENV/lib auditwheel repair "${EXCLUDES[@]}" --wheel-dir "$ROOT/dist" "$SPLIT"/out/creekdb-*.whl
# The connectors link libcreekdb, which the creekdb wheel provides (loaded before them, found by SONAME).
LD_LIBRARY_PATH=$PRIVATE:$BASE/creekdb:$ENV/lib auditwheel repair "${EXCLUDES[@]}" --exclude 'libcreekdb.so' \
    --exclude 'libstdc++-creekdb.so.6' --wheel-dir "$ROOT/dist" "$SPLIT"/out/creekdb_connectors-*.whl
# The shared C++ runtime: into the creekdb wheel next to libcreekdb (RPATH $ORIGIN), and every ELF file of both
# wheels that names libstdc++.so.6 names it instead. The connectors find it by SONAME, loaded with libcreekdb.
FIX=$ROOT/build/wheel-fix
rm -rf "$FIX"
mkdir -p "$FIX/out"
for wheel in "$ROOT"/dist/creekdb-*.whl "$ROOT"/dist/creekdb_connectors-*.whl; do
    python -m wheel unpack --dest "$FIX" "$wheel"
done
for tree in "$FIX"/*/; do
    while IFS= read -r -d '' elf; do
        if patchelf --print-needed "$elf" 2>/dev/null | grep -qx 'libstdc++.so.6'; then
            chmod u+w "$elf"
            patchelf --replace-needed libstdc++.so.6 libstdc++-creekdb.so.6 "$elf"
        fi
    done < <(find "$tree" -name '*.so*' -type f -print0)
done
cp "$PRIVATE/libstdc++-creekdb.so.6" "$(ls -d "$FIX"/creekdb-[0-9]*)/creekdb/"
rm -f "$ROOT"/dist/creekdb-*.whl "$ROOT"/dist/creekdb_connectors-*.whl
for tree in "$FIX"/creekdb-[0-9]* "$FIX"/creekdb_connectors-*; do
    python -m wheel pack --dest-dir "$ROOT/dist" "$tree"
done
if find "$FIX" -name '*.so*' -type f -exec patchelf --print-needed {} \; 2>/dev/null | grep -qx 'libstdc++.so.6'; then
    echo "a library of the wheels still names libstdc++.so.6" >&2
    exit 1
fi
# auditwheel judges a symbol version by its name, not by who provides it: DuckDB's CXXABI_1.3.15 looks like
# a demand on the system's libstdc++ and gives manylinux_2_39, though the private copy above provides it.
# What the wheels need from the system stops at glibc 2.34 and the GCC 7 libgcc_s of that tag.
python -m wheel tags --remove --platform-tag manylinux_2_34_x86_64 "$ROOT"/dist/creekdb-*.whl "$ROOT"/dist/creekdb_connectors-*.whl
ls -la "$ROOT"/dist/
