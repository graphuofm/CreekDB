#!/usr/bin/env bash
# Builds the static libraries a self-contained libcreekdb links (CMake -DCREEKDB_STATIC_DEPS=ON,
# scripts/make_release.sh --static): libcudf, RMM, rapids-logger (with spdlog/fmt), kvikio
# (without remote I/O, so no libcurl), nanoarrow, zstd, librtcx and zlib from source, nvCOMP as
# NVIDIA's static library. The CUDA runtime, NVRTC and nvJitLink come as static libraries from the
# conda env creekdb-cu129 (conda/creekdb-static.yml); nothing of RAPIDS is taken from conda.
#
#   scripts/build_static_deps.sh            # builds; prints the install prefix (only that) on stdout
#   scripts/build_static_deps.sh --prefix   # only prints the install prefix
#   scripts/build_static_deps.sh --archs    # only prints the CMAKE_CUDA_ARCHITECTURES it builds for
#
# Versions are those of the conda packages the development build uses (conda/environment.yml), each
# pinned by commit and checked after cloning: libcudf 26.10.02, librmm and libkvikio 26.10.00, rapids-cmake
# 26.10.00 (rapids-cmake-sha; it pins the other CPM dependencies: rapids-logger, spdlog, nanoarrow, zstd,
# rtcx, CCCL, cuco, flatbuffers, dlpack), nvCOMP 5.3.0.16 and zlib 1.3.1 by SHA-256. Everything is in one
# directory outside the checkout, kept between runs:
#   $CREEKDB_STATIC_DEPS_DIR (default ~/creekdb-static-deps)
#     downloads/        nvCOMP and zlib archives
#     src/              git checkouts of cudf, rmm, kvikio
#     build/<tag>/      build tree (3 GB with the release architectures; may be deleted after a
#                       successful run, a later run then starts from scratch)
#     <tag>/            the install prefix (1.5 GB): lib/libcudf.a, lib/cmake/..., include/, and
#                       creekdb-static-deps.txt, the record of what it was built from (written last;
#                       with it a run does nothing, make_release.sh --static compares the architectures)
# <tag> is cu<CUDA version>-<architectures>, e.g. cu129-release.
#
# Env: STATIC_ARCH  GPU architectures (default release: machine code for sm_70, 75, 80, 86, 90, 100 and
#                   120, PTX of compute_120; sm_89 runs the sm_86 code, docs/platforms.md). Any
#                   CMAKE_CUDA_ARCHITECTURES value works, e.g. STATIC_ARCH=86 for this machine only.
#      JOBS         parallel compile jobs (default 6; nvcc on libcudf takes up to ~4 GB each)
#      CREEKDB_CONDA_ROOT  conda base (default ~/miniforge3)
# Downloads from github.com and developer.download.nvidia.com; the tests do not.
# Time on a 32-core machine shared with other builds, JOBS=6, release architectures: see handoff/slim.md.
set -euo pipefail
CONDA_ROOT=${CREEKDB_CONDA_ROOT:-$HOME/miniforge3}
ENV=$CONDA_ROOT/envs/creekdb-cu129
DEPS=${CREEKDB_STATIC_DEPS_DIR:-$HOME/creekdb-static-deps}
ARCH=${STATIC_ARCH:-release}
JOBS=${JOBS:-6}
CUDF_TAG=v26.10.02
CUDF_SHA=2cd6c6c087c6f4ec566e20269bc8e7d87c522ed9
RMM_TAG=v26.10.00
RMM_SHA=5ab042503a8c01efa3dba058cbdc9405b84aacfb
KVIKIO_TAG=v26.10.00
KVIKIO_SHA=5530d767aeb55f63db59a7bb64f2745e8061eee5
RAPIDS_CMAKE_SHA=c47d47dbe2a60a71c2b5de300f4c2b09cc809bff # v26.10.00 (= release/26.10 on 2026-12-13)
NVCOMP_VERSION=5.3.0.16
NVCOMP_SHA256=1def6bb0fa51d8ea3fe0c43ae1c58df2f63808ced7444267e14245583ec23f6f
ZLIB_VERSION=1.3.1
ZLIB_SHA256=9a93b2b7dfdac77ceba5a558a580e74667dd6fede4585b91eefb60f03b72df23

if [ ! -x "$ENV/bin/nvcc" ]; then
    echo "build_static_deps.sh: no conda env $ENV; create it with: conda env create -f conda/creekdb-static.yml" >&2
    exit 1
fi
export PATH=$ENV/bin:$PATH
CUDA_VERSION=$(nvcc --version | sed -n 's/.*release \([0-9]*\)\.\([0-9]*\).*/\1\2/p')
case $ARCH in
release) ARCHS="70-real;75-real;80-real;86-real;90-real;100-real;120" ;;
*) ARCHS=$ARCH ;;
esac
TAG=cu$CUDA_VERSION-$(printf '%s' "$ARCH" | tr ';' '_')
PREFIX=$DEPS/$TAG
BUILD=$DEPS/build/$TAG
RECORD="cuda=$CUDA_VERSION
archs=$ARCHS
cudf=$CUDF_SHA
rmm=$RMM_SHA
kvikio=$KVIKIO_SHA
rapids-cmake=$RAPIDS_CMAKE_SHA
nvcomp=$NVCOMP_VERSION"
case ${1:-} in
--prefix) echo "$PREFIX"; exit 0 ;;
--archs) echo "$ARCHS"; exit 0 ;;
esac
if [ -f "$PREFIX/creekdb-static-deps.txt" ]; then
    if [ "$(cat "$PREFIX/creekdb-static-deps.txt")" = "$RECORD" ]; then
        echo "build_static_deps.sh: $PREFIX is built (creekdb-static-deps.txt)" >&2
        echo "$PREFIX"
        exit 0
    fi
    echo "build_static_deps.sh: $PREFIX was built from other sources or architectures" \
        "(creekdb-static-deps.txt); remove it first" >&2
    exit 1
fi
exec 3>&1 1>&2 # progress on stderr, the prefix on stdout
mkdir -p "$DEPS/downloads" "$DEPS/src" "$BUILD" "$PREFIX"
CC=$ENV/bin/x86_64-conda-linux-gnu-gcc
CXX=$ENV/bin/x86_64-conda-linux-gnu-g++
START=$(date +%s)

fetch() { # url file sha256
    local file=$DEPS/downloads/$2
    if [ ! -f "$file" ]; then
        curl -fsSL -o "$file.part" "$1"
        mv "$file.part" "$file"
    fi
    echo "$3  $file" | sha256sum -c --quiet - || { echo "build_static_deps.sh: $file: wrong SHA-256" >&2; exit 1; }
}
checkout() { # repo tag commit dir
    local dir=$DEPS/src/$4
    if [ ! -d "$dir/.git" ]; then
        git clone -q -c advice.detachedHead=false --depth 1 --branch "$2" "https://github.com/rapidsai/$1.git" "$dir"
    fi
    # The commit, not only the tag name: a tag can be moved.
    [ "$(git -C "$dir" rev-parse HEAD)" = "$3" ] ||
        { echo "build_static_deps.sh: $dir is not at $3 ($2)" >&2; exit 1; }
}

# 1. Sources and archives.
checkout cudf "$CUDF_TAG" "$CUDF_SHA" "cudf-${CUDF_TAG#v}"
checkout rmm "$RMM_TAG" "$RMM_SHA" "rmm-${RMM_TAG#v}"
checkout kvikio "$KVIKIO_TAG" "$KVIKIO_SHA" "kvikio-${KVIKIO_TAG#v}"
NVCOMP_NAME=nvcomp-linux-x86_64-${NVCOMP_VERSION}_cuda12-archive
fetch "https://developer.download.nvidia.com/compute/nvcomp/redist/nvcomp/linux-x86_64/$NVCOMP_NAME.tar.xz" \
    "$NVCOMP_NAME.tar.xz" "$NVCOMP_SHA256"
fetch "https://github.com/madler/zlib/releases/download/v$ZLIB_VERSION/zlib-$ZLIB_VERSION.tar.gz" \
    "zlib-$ZLIB_VERSION.tar.gz" "$ZLIB_SHA256"
# nvCOMP: unpacked into the build tree; libcudf's CMake takes it from there (FETCHCONTENT_SOURCE_DIR)
# instead of downloading it again, and installs libnvcomp_static.a into the prefix.
if [ ! -f "$BUILD/$NVCOMP_NAME/lib/libnvcomp_static.a" ]; then
    tar -xJf "$DEPS/downloads/$NVCOMP_NAME.tar.xz" -C "$BUILD"
fi

# 2. zlib (libcudf's host-side deflate): static, position-independent.
if [ ! -f "$PREFIX/lib/libz.a" ]; then
    tar -xzf "$DEPS/downloads/zlib-$ZLIB_VERSION.tar.gz" -C "$BUILD"
    (cd "$BUILD/zlib-$ZLIB_VERSION" && CC=$CC CFLAGS="-O2 -fPIC" ./configure --static --prefix="$PREFIX" >/dev/null &&
        make -s -j "$JOBS" >/dev/null && make -s install >/dev/null)
fi

# 3. libcudf and its dependencies. CUDF_BUILD_STATIC_DEPS=FORCE builds every CPM dependency from
#    source as a static library and links NVRTC and nvJitLink statically into librtcx; rmm and kvikio
#    are the checkouts above (CPM_<name>_SOURCE), the rest at the versions rapids-cmake 26.10 pins.
#    No tests, no test utilities, no remote I/O in kvikio (it would link libcurl). No Python lookup:
#    it would add the RAPIDS wheels of a Python site-packages to the search path.
#    Path maps: no directory of this machine in __FILE__ (assertion messages); make_release.sh checks.
#    Function sections: the final link (--gc-sections) drops what libcreekdb does not call.
SRC=$DEPS/src/cudf-${CUDF_TAG#v}/cpp
FLAGS="-ffunction-sections -fdata-sections -fmacro-prefix-map=$DEPS/=creekdb-static-deps/ -fmacro-prefix-map=$CONDA_ROOT/=conda/"
REAL_CONDA=$(realpath "$CONDA_ROOT")
[ "$REAL_CONDA" = "$CONDA_ROOT" ] || FLAGS="$FLAGS -fmacro-prefix-map=$REAL_CONDA/=conda/"
export CFLAGS="$FLAGS" CXXFLAGS="$FLAGS" CUDAFLAGS="-Xcompiler=${FLAGS// /,}"
if [ ! -f "$BUILD/cudf/build.ninja" ]; then
    cmake -S "$SRC" -B "$BUILD/cudf" -G Ninja -Wno-dev \
        -DCMAKE_BUILD_TYPE=Release \
        -Drapids-cmake-sha="$RAPIDS_CMAKE_SHA" \
        -DCMAKE_INSTALL_PREFIX="$PREFIX" \
        -DCMAKE_PREFIX_PATH="$PREFIX" \
        -DCMAKE_C_COMPILER="$CC" -DCMAKE_CXX_COMPILER="$CXX" \
        -DCMAKE_CUDA_COMPILER="$ENV/bin/nvcc" -DCMAKE_CUDA_HOST_COMPILER="$CXX" \
        "-DCMAKE_CUDA_ARCHITECTURES=$ARCHS" \
        -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
        -DCMAKE_DISABLE_FIND_PACKAGE_Python=ON \
        -DBUILD_SHARED_LIBS=OFF \
        -DCUDF_BUILD_STATIC_DEPS=FORCE \
        -DCUDA_STATIC_RUNTIME=ON \
        -DBUILD_TESTS=OFF -DBUILD_BENCHMARKS=OFF \
        -DCUDF_BUILD_TESTUTIL=OFF -DCUDF_BUILD_STREAMS_TEST_UTIL=OFF \
        -DCUDF_KVIKIO_REMOTE_IO=OFF \
        -DCUDA_WARNINGS_AS_ERRORS=OFF \
        -DZLIB_ROOT="$PREFIX" -DZLIB_USE_STATIC_LIBS=ON \
        -DCPM_rmm_SOURCE="$DEPS/src/rmm-${RMM_TAG#v}" \
        -DCPM_kvikio_SOURCE="$DEPS/src/kvikio-${KVIKIO_TAG#v}" \
        -DFETCHCONTENT_SOURCE_DIR_NVCOMP_PROPRIETARY_BINARY="$BUILD/$NVCOMP_NAME" \
        >"$BUILD/cudf-configure.log" 2>&1 ||
        { tail -n 40 "$BUILD/cudf-configure.log" >&2; exit 1; }
fi
ninja -C "$BUILD/cudf" -j "$JOBS"
cmake --install "$BUILD/cudf" >"$BUILD/cudf-install.log"
# DLPack's header (libcudf uses it inside; CreekDB's DLPack export includes it): libcudf does not install it.
mkdir -p "$PREFIX/include/dlpack"
cp "$BUILD/cudf/_deps/dlpack-src/include/dlpack/dlpack.h" "$PREFIX/include/dlpack/"
printf '%s\n' "$RECORD" >"$PREFIX/creekdb-static-deps.txt"
END=$(date +%s)
echo "build_static_deps.sh: $TAG done in $(((END - START) / 60)) min" >&2
echo "$PREFIX" >&3
