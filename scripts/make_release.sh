#!/usr/bin/env bash
# Builds the prebuilt release artifacts into <outdir> (docs/install.md says how they are used):
#
#   creek-<version>-linux-x86_64.tar.gz    creek for PostgreSQL 14 to 18: a creek.so per version, libcreekdb
#                                          and its plug-ins, try.sh, install.sh, cookbook.sql,
#                                          environment.yml (the run-time conda env)
#   creekdb-<version>-cp312-*.whl          the engine for Python (tools/python/build_wheel.sh)
#   creekdb_connectors-<version>-*.whl     its connector plug-ins (creekdb[connectors])
#   SHA256SUMS
#
#   scripts/make_release.sh [--no-wheel] <outdir>
#
# Env: CUDA_ARCH  GPU architectures (default release: sm_70 to sm_90 plus compute_90 PTX, docs/platforms.md);
#                 CUDA_ARCH=86 makes a quick tarball for this machine's GPU only, to test the layout
#      JOBS       parallel compile jobs (default 8)
#      CREEK_PG_EXTRA  pg_config paths (;-separated) of the PostgreSQL versions besides the creekdb-pg env's
#                 (18) to build creek.so for. Unset: those of the conda envs creekdb-pg14 ... creekdb-pg17
#                 that exist (conda create -n creekdb-pg<N> -c conda-forge postgresql=<N>); the missing
#                 ones are named and left out. Set and empty (CREEK_PG_EXTRA=): PostgreSQL 18 only.
# Builds in build/rel-<arch> (conda env creekdb) and build/rel-<arch>-wheel (env creekdb-py), so
# build/release is left alone. Nothing is uploaded, tagged or published.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
WHEEL=1
if [ "${1:-}" = --no-wheel ]; then
    WHEEL=0
    shift
fi
OUT=${1:?usage: scripts/make_release.sh [--no-wheel] <outdir>}
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
if [ -n "$(ls -A "$OUT")" ]; then
    echo "make_release.sh: $OUT is not empty" >&2
    exit 1
fi
ARCH=${CUDA_ARCH:-release}
JOBS=${JOBS:-8}
CONDA_ROOT=${CREEKDB_CONDA_ROOT:-$HOME/miniforge3}
ENV=$CONDA_ROOT/envs/creekdb
VERSION=$(sed -n 's/^#define CREEKDB_VERSION "\(.*\)"$/\1/p' "$ROOT/include/creekdb/version.h")
BUILD=$ROOT/build/rel-$ARCH
NAME=creek-$VERSION-linux-x86_64
export PATH=$ENV/bin:$PATH
START=$(date +%s)

# No path of the build machine in the binaries: __FILE__ of the conda headers (assertions in RMM, cuDF,
# libstdc++) and of our own sources becomes relative. Read by CMake at a build directory's first configure.
MAPS="-fmacro-prefix-map=$CONDA_ROOT/=conda/ -fmacro-prefix-map=$ROOT/="
REAL_CONDA=$(realpath "$CONDA_ROOT")
[ "$REAL_CONDA" = "$CONDA_ROOT" ] || MAPS="$MAPS -fmacro-prefix-map=$REAL_CONDA/=conda/"
export CFLAGS="$MAPS" CXXFLAGS="$MAPS" CUDAFLAGS="-Xcompiler=${MAPS// /,}"
if [ -f "$BUILD/CMakeCache.txt" ] && ! grep -q '^CMAKE_CXX_FLAGS:STRING=.*fmacro-prefix-map' "$BUILD/CMakeCache.txt"; then
    echo "make_release.sh: $BUILD was configured without the path maps; remove it and run again" >&2
    exit 1
fi

# 1. The engine, its plug-ins and creek.so. creek.so's default creek.engine_library is the bare name, which
#    its RPATH (set below) resolves to the libcreekdb next to it.
cd "$ROOT"
CUDA_ARCH=$ARCH CREEKDB_BUILD_DIR=$BUILD JOBS=$JOBS scripts/build.sh creek
# creek.so for each PostgreSQL version (pg/CMakeLists.txt: CREEKDB_PG_CONFIGS_EXTRA, built with target creek).
if [ -n "${CREEK_PG_EXTRA+set}" ]; then
    PG_EXTRA=$CREEK_PG_EXTRA
else
    PG_EXTRA=
    for v in 14 15 16 17; do
        c=$CONDA_ROOT/envs/creekdb-pg$v/bin/pg_config
        if [ -x "$c" ]; then
            PG_EXTRA="$PG_EXTRA;$c"
        else
            echo "make_release.sh: no conda env creekdb-pg$v: the release has no creek.so for PostgreSQL $v" >&2
        fi
    done
    PG_EXTRA=${PG_EXTRA#;}
fi
IFS=';' read -r -a PG_CONFIGS <<<"$PG_EXTRA"
for c in "${PG_CONFIGS[@]}"; do
    [ -x "$c" ] || { echo "make_release.sh: no $c (CREEK_PG_EXTRA)" >&2; exit 1; }
done
cmake -B "$BUILD" -Wno-dev -DCREEK_DEFAULT_ENGINE=libcreekdb.so "-DCREEKDB_PG_CONFIGS_EXTRA=$PG_EXTRA" >"$BUILD/creek_configure.log" 2>&1 ||
    { tail -n 40 "$BUILD/creek_configure.log" >&2; exit 1; }
ninja -C "$BUILD" -j "$JOBS" creek >/dev/null
BUILT=$(date +%s)

# 2. The tarball, staged in a fresh temporary directory.
TMP=$(mktemp -d "${TMPDIR:-/tmp}/creek_release.XXXXXX")
cleanup() { case $TMP in */creek_release.??????) find "$TMP" -depth -delete ;; esac; }
trap cleanup EXIT
STAGE=$TMP/$NAME
mkdir -p "$STAGE/lib" "$STAGE/pg/share/extension"
SONAME=$(readelf -d "$BUILD/libcreekdb.so" | sed -n 's/.*(SONAME).*\[\(.*\)\]/\1/p')
cp -L "$BUILD/libcreekdb.so" "$STAGE/lib/libcreekdb.so.$VERSION"
ln -s "libcreekdb.so.$VERSION" "$STAGE/lib/$SONAME"
ln -s "$SONAME" "$STAGE/lib/libcreekdb.so"
# The connector plug-ins (duckdb, sqlite, postgres, httpfs, llm) stay out: creek does not load them.
cp "$BUILD/libcreekdb_cugraph.so" "$BUILD/libcreekdb_cuvs.so" "$STAGE/lib/"
# pg/<major>/lib/creek.so: pg/lib of the build is the creekdb-pg env's version, pg/<major>/lib the others.
MAIN_PG=$(sed -n 's/^CREEKDB_PG_CONFIG:FILEPATH=//p' "$BUILD/CMakeCache.txt")
MAIN_MAJOR=$("$MAIN_PG" --version | sed -n 's/^PostgreSQL \([0-9]*\).*/\1/p')
mkdir -p "$STAGE/pg/$MAIN_MAJOR/lib"
cp "$BUILD/pg/lib/creek.so" "$STAGE/pg/$MAIN_MAJOR/lib/"
for c in "${PG_CONFIGS[@]}"; do
    m=$("$c" --version | sed -n 's/^PostgreSQL \([0-9]*\).*/\1/p')
    mkdir -p "$STAGE/pg/$m/lib"
    cp "$BUILD/pg/$m/lib/creek.so" "$STAGE/pg/$m/lib/"
done
CREEK_SOS=("$STAGE"/pg/[0-9]*/lib/creek.so)
# creek.so finds libcreekdb in creekdb/ beside it (RPATH): in the tree a link to lib/, installed a directory.
for f in "${CREEK_SOS[@]}"; do ln -s ../../../lib "$(dirname "$f")/creekdb"; done
cp "$BUILD"/pg/share/extension/creek.control "$BUILD"/pg/share/extension/creek--*.sql "$STAGE/pg/share/extension/"
chmod u+w "$STAGE"/lib/*.so* "${CREEK_SOS[@]}"
x86_64-conda-linux-gnu-strip --strip-unneeded "$STAGE/lib/libcreekdb.so.$VERSION" "$STAGE"/lib/libcreekdb_*.so \
    "${CREEK_SOS[@]}"
# RPATH: libcreekdb and the plug-ins look next to themselves, then in rapids/ (a link to the conda env's
# lib that install.sh and try.sh make when the server is not from that env), then in the PostgreSQL
# server's own RPATH (a conda server's lib); creek.so looks in creekdb/ beside it only (installed by
# install.sh; in the tree the link made above). All stay DT_RPATH, which, unlike DT_RUNPATH, lets the
# loader also search the RPATH of the objects that loaded them.
cat >"$TMP/rpath.cmake" <<'CMAKE'
file(RPATH_SET FILE "${file}" NEW_RPATH "${rpath}")
CMAKE
for f in "$STAGE/lib/libcreekdb.so.$VERSION" "$STAGE"/lib/libcreekdb_*.so; do
    cmake -Dfile="$f" -Drpath='$ORIGIN:$ORIGIN/rapids' -P "$TMP/rpath.cmake"
done
for f in "${CREEK_SOS[@]}"; do
    cmake -Dfile="$f" -Drpath='$ORIGIN/creekdb' -P "$TMP/rpath.cmake"
done
for f in "$STAGE/lib/libcreekdb.so.$VERSION" "$STAGE"/lib/libcreekdb_*.so "${CREEK_SOS[@]}"; do
    readelf -d "$f" | grep -q '(RPATH).*\[\$ORIGIN' || { echo "make_release.sh: RPATH of $f not set" >&2; exit 1; }
done
if grep -l "$HOME" "$STAGE"/lib/*.so* "${CREEK_SOS[@]}" 2>/dev/null; then
    echo "make_release.sh: the files above contain $HOME" >&2
    exit 1
fi
cp "$ROOT/pg/try.sh" "$ROOT/pg/install.sh" "$ROOT/pg/creek_env.sh" "$ROOT/pg/cookbook.sql" "$ROOT/LICENSE" "$ROOT/NOTICE" "$STAGE/"
cp "$ROOT/conda/creek-runtime.yml" "$STAGE/environment.yml"
PGVERS=$(cd "$STAGE/pg" && ls -d [0-9]* | sort -n | paste -sd ' ' | sed 's/ /, /g')
cat >"$STAGE/README.md" <<README
# creek $VERSION for PostgreSQL $PGVERS, prebuilt

Linux x86-64, an NVIDIA GPU of architecture sm_70 or newer (built for: $ARCH), an NVIDIA driver for CUDA 12, and conda.

    conda env create -f environment.yml     # run time only: RAPIDS 26.10, CUDA 12.6 runtime, PostgreSQL 18
    conda activate creek
    ./try.sh                                # a private server with a sample graph, then psql
    ./try.sh < cookbook.sql                 # or: run the cookbook statements

Into a PostgreSQL ($PGVERS) you already have (a distribution or PGDG package, say), with the env
above active for its RAPIDS libraries:

    ./install.sh                            # or: sudo ./install.sh --pg-bin DIR --rapids "\$CONDA_PREFIX/lib"

It prints the postgresql.conf lines to add. docs/install.md in the repository has the details:
https://github.com/graphuofm/CreekDB/blob/main/docs/install.md
README
tar -C "$TMP" --owner=0 --group=0 --numeric-owner --sort=name -czf "$OUT/$NAME.tar.gz" "$NAME"

# 3. The wheels.
if [ "$WHEEL" = 1 ]; then
    CUDA_ARCH=$ARCH JOBS=$JOBS SKBUILD_BUILD_DIR=$ROOT/build/rel-$ARCH-wheel "$ROOT/tools/python/build_wheel.sh"
    cp "$ROOT"/dist/creekdb-"$VERSION"-*.whl "$ROOT"/dist/creekdb_connectors-"$VERSION"-*.whl "$OUT/"
fi

cd "$OUT"
sha256sum -- * >SHA256SUMS
END=$(date +%s)
echo "make_release.sh: arch $ARCH; engine + creek $(((BUILT - START) / 60)) min, all $(((END - START) / 60)) min"
ls -l "$OUT"
