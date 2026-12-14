#!/usr/bin/env bash
# Configures (once) and builds this checkout in build/release. Arguments are ninja targets; none
# builds everything.   JOBS=6 scripts/build.sh common_test
# `scripts/build.sh creek` builds the PostgreSQL extension and the engine library it loads.
#
# CREEKDB_ENV=creekdb-py selects another conda env (default creekdb, build/release). Its build directory is
# build/<env>, so builds against different copies of libcudf never mix; see tools/python/README.md.
#
# CUDA_ARCH picks the GPU architectures (default 86, this machine's; fast). CUDA_ARCH=release builds
# the project default, sm_70 to sm_90 plus PTX (guide D10; several times the CUDA compile time), and
# CUDA_ARCH=70-virtual PTX only, which the driver compiles at load (exercises the sm_70 code paths
# here). CREEKDB_BUILD_DIR puts a build with other architectures in its own directory:
#   CUDA_ARCH=release CREEKDB_BUILD_DIR=build/all scripts/build.sh creekdb
#
# CREEKDB_STATIC_DEPS=<prefix of scripts/build_static_deps.sh> builds the self-contained library
# (-DCREEKDB_STATIC_DEPS=ON) with the env creekdb-cu129 in build/static; see docs/install.md.
set -euo pipefail
ROOT=$(git rev-parse --show-toplevel)
STATIC_PREFIX=${CREEKDB_STATIC_DEPS:-}
if [ -n "$STATIC_PREFIX" ]; then
    ENV_NAME=${CREEKDB_ENV:-creekdb-cu129}
else
    ENV_NAME=${CREEKDB_ENV:-creekdb}
fi
ENV=${CREEKDB_CONDA_ROOT:-$HOME/miniforge3}/envs/$ENV_NAME
export PATH=$ENV/bin:$PATH
# Lets checkouts in different directories (agent worktrees) share ccache entries.
export CCACHE_BASEDIR=${CCACHE_BASEDIR:-$(dirname "$ROOT")} CCACHE_NOHASHDIR=1 CCACHE_MAXSIZE=30G
BUILD=$ROOT/build/release
EXTRA_CMAKE_ARGS=()
PREFIX_PATH=$ENV
if [ -n "$STATIC_PREFIX" ]; then
    BUILD=$ROOT/build/static
    PREFIX_PATH="$STATIC_PREFIX;$ENV"
    EXTRA_CMAKE_ARGS+=(-DCREEKDB_STATIC_DEPS=ON)
elif [ "$ENV_NAME" != creekdb ]; then
    BUILD=$ROOT/build/$ENV_NAME
    EXTRA_CMAKE_ARGS+=("-DPython_EXECUTABLE=$ENV/bin/python")
fi
if [ -n "${CREEKDB_BUILD_DIR:-}" ]; then
    case $CREEKDB_BUILD_DIR in /*) BUILD=$CREEKDB_BUILD_DIR ;; *) BUILD=$ROOT/$CREEKDB_BUILD_DIR ;; esac
fi
# Development builds target this machine's GPU only (RTX A5000, sm_86); without this script, or with
# CUDA_ARCH=release, the project default (CMakeLists.txt) is sm_70 to sm_90 plus compute_90 PTX.
ARCH=${CUDA_ARCH:-86}
# A static build directory keeps the libcudf it found at its first configure (cudf_DIR & co. are cached):
# another prefix needs another directory.
if [ -n "$STATIC_PREFIX" ] && [ -f "$BUILD/CMakeCache.txt" ] &&
    [ "$(sed -n 's/^CMAKE_PREFIX_PATH:[A-Z]*=//p' "$BUILD/CMakeCache.txt")" != "$PREFIX_PATH" ]; then
    echo "build.sh: $BUILD was configured with another CMAKE_PREFIX_PATH than $PREFIX_PATH" \
        "(CREEKDB_STATIC_DEPS); remove it or set CREEKDB_BUILD_DIR" >&2
    exit 1
fi
if [ -f "$BUILD/CMakeCache.txt" ] &&
    ! grep -qE "^CMAKE_CUDA_ARCHITECTURES:[A-Z]+=$ARCH\$" "$BUILD/CMakeCache.txt"; then
    cmake -B "$BUILD" "-DCMAKE_CUDA_ARCHITECTURES=$ARCH" >/dev/null
fi
# libcudf needs a newer libstdc++ than the one gcc 13 links by default; the env ships it.
if [ ! -f "$BUILD/build.ninja" ]; then
    cmake -S "$ROOT" -B "$BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Release \
        "-DCMAKE_CUDA_ARCHITECTURES=$ARCH" \
        -DCMAKE_PREFIX_PATH="$PREFIX_PATH" \
        -DCMAKE_C_COMPILER="$ENV/bin/x86_64-conda-linux-gnu-gcc" \
        -DCMAKE_CXX_COMPILER="$ENV/bin/x86_64-conda-linux-gnu-g++" \
        -DCMAKE_CUDA_COMPILER="$ENV/bin/nvcc" \
        -DCMAKE_CUDA_HOST_COMPILER="$ENV/bin/x86_64-conda-linux-gnu-g++" \
        -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
        -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache \
        "-DCMAKE_EXE_LINKER_FLAGS=-L$ENV/lib -Wl,-rpath,$ENV/lib" \
        "-DCMAKE_SHARED_LINKER_FLAGS=-L$ENV/lib -Wl,-rpath,$ENV/lib" \
        "${EXTRA_CMAKE_ARGS[@]+"${EXTRA_CMAKE_ARGS[@]}"}" >/dev/null
fi
# The creek PostgreSQL extension is off by default; asking for the target turns it on. PG_CONFIG
# picks the PostgreSQL to build for (default: the conda env creekdb-pg, see pg/CMakeLists.txt).
for target in "$@"; do
    if [ "$target" = creek ] && ! grep -q '^CREEKDB_BUILD_PG:BOOL=ON$' "$BUILD/CMakeCache.txt"; then
        cmake -B "$BUILD" -DCREEKDB_BUILD_PG=ON ${PG_CONFIG:+"-DCREEKDB_PG_CONFIG=$PG_CONFIG"} >/dev/null
    fi
done
ninja -C "$BUILD" -j "${JOBS:-6}" "$@"
