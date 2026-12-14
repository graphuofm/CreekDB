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
#   scripts/make_release.sh [--static [--prune LIST]] [--no-wheel] <outdir>
#
# --static: the self-contained tarball creek-<version>-linux-x86_64-static.tar.gz instead (no wheels):
#   libcreekdb links libcudf, RMM, kvikio, nvCOMP, the CUDA runtime, NVRTC and libstdc++ statically, so it
#   needs only glibc and the NVIDIA driver; no environment.yml, and bin/creekdb (the shell) is included.
#   Built with the conda env creekdb-cu129 (conda/creekdb-static.yml) against scripts/build_static_deps.sh's
#   prefix (built first if missing, DEPS_JOBS jobs, default 6; CREEKDB_STATIC_DEPS names another prefix).
#   No cuVS plug-in: vector indexes are exact at every size (no CAGRA). The prefix must have been built
#   for the same architectures (its creekdb-static-deps.txt).
# --prune LIST (with --static): keep only this device code in libcreekdb, by nvprune on its objects and
#   archives and a second link, without building anything again. LIST: architectures, comma-separated,
#   ptxNN for PTX, e.g. 70,80,90,100,120,ptx120 (one machine code per major version, 494 instead of
#   603 MB compressed; docs/platforms.md has the sizes and which GPUs then run which code).
#
# Env: CUDA_ARCH  GPU architectures (default release: sm_70 to sm_90 plus compute_90 PTX, docs/platforms.md;
#                 with --static sm_70 to sm_120 plus compute_120 PTX);
#                 CUDA_ARCH=86 makes a quick tarball for this machine's GPU only, to test the layout
#      JOBS       parallel compile jobs (default 8)
#      CREEK_PG_EXTRA  pg_config paths (;-separated) of the PostgreSQL versions besides the creekdb-pg env's
#                 (18) to build creek.so for. Unset: those of the conda envs creekdb-pg14 ... creekdb-pg17
#                 that exist (conda create -n creekdb-pg<N> -c conda-forge postgresql=<N>); the missing
#                 ones are named and left out. Set and empty (CREEK_PG_EXTRA=): PostgreSQL 18 only.
# Builds in build/rel-<arch> (conda env creekdb) and build/rel-<arch>-wheel (env creekdb-py), with
# --static in build/rel-static-<arch>, so build/release is left alone. Nothing is uploaded, tagged or published.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
WHEEL=1
STATIC=0
PRUNE=
while [ $# -gt 0 ]; do
    case $1 in
    --no-wheel) WHEEL=0 ;;
    --static) STATIC=1 WHEEL=0 ;;
    --prune) PRUNE=${2:?--prune needs a list, e.g. 70,80,90,100,120,ptx120}; shift ;;
    *) break ;;
    esac
    shift
done
OUT=${1:?usage: scripts/make_release.sh [--static [--prune LIST]] [--no-wheel] <outdir>}
[ -z "$PRUNE" ] || [ "$STATIC" = 1 ] || { echo "make_release.sh: --prune goes with --static" >&2; exit 1; }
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
START=$(date +%s)
STATIC_DEPS=
if [ "$STATIC" = 1 ]; then
    ENV=$CONDA_ROOT/envs/creekdb-cu129
    BUILD=$ROOT/build/rel-static-$ARCH
    NAME=creek-$VERSION-linux-x86_64-static
    STATIC_DEPS=${CREEKDB_STATIC_DEPS:-$(STATIC_ARCH=$ARCH "$ROOT/scripts/build_static_deps.sh" --prefix)}
    if [ ! -f "$STATIC_DEPS/lib/libcudf.a" ]; then
        STATIC_DEPS=$(STATIC_ARCH=$ARCH JOBS=${DEPS_JOBS:-6} "$ROOT/scripts/build_static_deps.sh")
    fi
    # libcudf's device code must be for the architectures the engine is built for.
    WANT=$(STATIC_ARCH=$ARCH "$ROOT/scripts/build_static_deps.sh" --archs)
    HAVE=$(sed -n 's/^archs=//p' "$STATIC_DEPS/creekdb-static-deps.txt" 2>/dev/null || true)
    if [ "$HAVE" != "$WANT" ]; then
        echo "make_release.sh: $STATIC_DEPS was built for architectures '${HAVE:-unknown}' (creekdb-static-deps.txt)," \
            "CUDA_ARCH=$ARCH needs '$WANT'; build that prefix with STATIC_ARCH=$ARCH scripts/build_static_deps.sh" >&2
        exit 1
    fi
fi
export PATH=$ENV/bin:$PATH

# No path of the build machine in the binaries: __FILE__ of the conda headers (assertions in RMM, cuDF,
# libstdc++) and of our own sources becomes relative. Read by CMake at a build directory's first configure.
MAPS="-fmacro-prefix-map=$CONDA_ROOT/=conda/ -fmacro-prefix-map=$ROOT/="
[ -z "$STATIC_DEPS" ] || MAPS="$MAPS -fmacro-prefix-map=$(dirname "$STATIC_DEPS")/=creekdb-static-deps/"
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
TARGETS=(creek)
[ "$STATIC" = 0 ] || TARGETS+=(creekdb_shell)
CREEKDB_STATIC_DEPS=$STATIC_DEPS CUDA_ARCH=$ARCH CREEKDB_BUILD_DIR=$BUILD JOBS=$JOBS scripts/build.sh "${TARGETS[@]}"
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
ninja -C "$BUILD" -j "$JOBS" "${TARGETS[@]}" >/dev/null
BUILT=$(date +%s)

# 2. The tarball, staged in a fresh temporary directory.
TMP=$(mktemp -d "${TMPDIR:-/tmp}/creek_release.XXXXXX")
cleanup() { case $TMP in */creek_release.??????) find "$TMP" -depth -delete ;; esac; }
trap cleanup EXIT
STAGE=$TMP/$NAME
mkdir -p "$STAGE/lib" "$STAGE/pg/share/extension"
SONAME=$(readelf -d "$BUILD/libcreekdb.so" | sed -n 's/.*(SONAME).*\[\(.*\)\]/\1/p')
ENGINE_SO=$BUILD/libcreekdb.so
if [ -n "$PRUNE" ]; then
    # libcreekdb linked again from its own link command, with every object and archive that has device
    # code replaced by an nvprune'd copy holding only LIST's.
    GENCODE=()
    IFS=, read -r -a KEEP <<<"$PRUNE"
    for k in "${KEEP[@]}"; do
        case $k in
        ptx[0-9]*) GENCODE+=(-gencode "arch=compute_${k#ptx},code=compute_${k#ptx}") ;;
        [0-9]*) GENCODE+=(-gencode "arch=compute_$k,code=sm_$k") ;;
        *) echo "make_release.sh: --prune: '$k' is neither NN nor ptxNN" >&2; exit 1 ;;
        esac
    done
    LINK=$(ninja -C "$BUILD" -t commands "libcreekdb.so.$VERSION" | tail -n 1)
    LINK=${LINK#*&& }
    LINK="${LINK%% && *} "
    mkdir -p "$TMP/prune"
    n=0
    declare -A DONE=()
    for w in $LINK; do
        case $w in *.o | *.a) ;; *) continue ;; esac
        [ -z "${DONE[$w]:-}" ] || continue
        DONE[$w]=1
        case $w in /*) src=$w ;; *) src=$BUILD/$w ;; esac
        # (grep without -q: it must read all of cuobjdump's output, or pipefail sees a SIGPIPE.)
        cuobjdump --list-elf --list-ptx "$src" 2>/dev/null | grep -E 'sm_|compute_' >/dev/null || continue
        n=$((n + 1))
        dst=$TMP/prune/$n-$(basename "$w")
        nvprune "${GENCODE[@]}" "$src" -o "$dst" 2>/dev/null
        LINK=${LINK//" $w "/" $dst "}
    done
    LINK=$(printf '%s' "$LINK" | sed -E "s# -o [^ ]+# -o $TMP/prune/libcreekdb.so#; s# -Wl,--dependency-file=[^ ]+##")
    (cd "$BUILD" && eval "$LINK")
    ENGINE_SO=$TMP/prune/libcreekdb.so
    ARCH="$ARCH, pruned to $PRUNE"
fi
cp -L "$ENGINE_SO" "$STAGE/lib/libcreekdb.so.$VERSION"
ln -s "libcreekdb.so.$VERSION" "$STAGE/lib/$SONAME"
ln -s "$SONAME" "$STAGE/lib/libcreekdb.so"
# The connector plug-ins (duckdb, sqlite, postgres, httpfs, llm) stay out: creek does not load them.
if [ "$STATIC" = 0 ]; then
    cp "$BUILD/libcreekdb_cuvs.so" "$STAGE/lib/"
else
    mkdir -p "$STAGE/bin"
    cp "$BUILD/tools/shell/creekdb" "$STAGE/bin/"
    # try.sh and install.sh (creek_env.sh) see from this file that no RAPIDS libraries are needed.
    echo "libcreekdb here links libcudf, RMM, the CUDA runtime, NVRTC and libstdc++ statically ($ARCH)" \
        >"$STAGE/lib/self-contained"
fi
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
# Every ELF file of the tree: libcreekdb, the plug-ins or the shell, the creek.so files.
BINARIES=("$STAGE/lib/libcreekdb.so.$VERSION" "${CREEK_SOS[@]}")
for f in "$STAGE"/lib/libcreekdb_*.so "$STAGE"/bin/*; do
    [ ! -e "$f" ] || BINARIES+=("$f")
done
chmod u+w "${BINARIES[@]}"
x86_64-conda-linux-gnu-strip --strip-unneeded "${BINARIES[@]}"
# RPATH: libcreekdb and the plug-ins look next to themselves, then in rapids/ (a link to the conda env's
# lib that install.sh and try.sh make when the server is not from that env), then in the PostgreSQL
# server's own RPATH (a conda server's lib); creek.so looks in creekdb/ beside it only (installed by
# install.sh; in the tree the link made above). All stay DT_RPATH, which, unlike DT_RUNPATH, lets the
# loader also search the RPATH of the objects that loaded them.
cat >"$TMP/rpath.cmake" <<'CMAKE'
file(RPATH_SET FILE "${file}" NEW_RPATH "${rpath}")
CMAKE
# The self-contained libcreekdb needs nothing beside it: RPATH $ORIGIN only.
LIBRPATH='$ORIGIN:$ORIGIN/rapids'
[ "$STATIC" = 0 ] || LIBRPATH='$ORIGIN'
for f in "$STAGE/lib/libcreekdb.so.$VERSION" "$STAGE"/lib/libcreekdb_*.so; do
    [ ! -e "$f" ] || cmake -Dfile="$f" -Drpath="$LIBRPATH" -P "$TMP/rpath.cmake"
done
for f in "${CREEK_SOS[@]}"; do
    cmake -Dfile="$f" -Drpath='$ORIGIN/creekdb' -P "$TMP/rpath.cmake"
done
[ ! -e "$STAGE/bin/creekdb" ] || cmake -Dfile="$STAGE/bin/creekdb" -Drpath='$ORIGIN/../lib' -P "$TMP/rpath.cmake"
for f in "${BINARIES[@]}"; do
    readelf -d "$f" | grep -q '(RPATH).*\[\$ORIGIN' || { echo "make_release.sh: RPATH of $f not set" >&2; exit 1; }
done
if grep -l "$HOME" "${BINARIES[@]}" 2>/dev/null; then
    echo "make_release.sh: the files above contain $HOME" >&2
    exit 1
fi
# The self-contained tree needs nothing but glibc, the NVIDIA driver (libcuda, opened at run time) and
# itself. It loads into a process that already has an older libstdc++ and OpenSSL (a distribution's
# PostgreSQL): no symbol imported from libstdc++; from libgcc_s.so.1 (shared, so that the process has one
# unwinder; CMakeLists.txt) nothing newer than GCC 7 had; glibc no newer than RHEL 9's (2.34).
if [ "$STATIC" = 1 ]; then
    for f in "${BINARIES[@]}"; do
        extra=$(readelf -d "$f" | sed -n 's/.*(NEEDED).*\[\(.*\)\]/\1/p' |
            grep -vxE 'libc\.so\.6|libm\.so\.6|libdl\.so\.2|libpthread\.so\.0|librt\.so\.1|ld-linux-x86-64\.so\.2|libgcc_s\.so\.1|libcuda\.so\.1|libcreekdb\.so\.[0-9.]+' || true)
        [ -z "$extra" ] || { echo "make_release.sh: $f needs $extra" >&2; exit 1; }
    done
    # The symbol versions the binaries use, from the dynamic symbols and the version-needs entries (a
    # file each, then grep: grep -q on a pipe under pipefail can fail the pipe by SIGPIPE).
    objdump -T "${BINARIES[@]}" >"$TMP/dynsym.txt"
    readelf -V "${BINARIES[@]}" >"$TMP/versions.txt"
    cat "$TMP/dynsym.txt" "$TMP/versions.txt" >"$TMP/allversions.txt"
    if grep -qE 'GLIBCXX_|CXXABI_' "$TMP/allversions.txt"; then
        grep -E 'GLIBCXX_|CXXABI_' "$TMP/allversions.txt" | head -n 5 >&2
        echo "make_release.sh: a binary above imports from libstdc++" >&2
        exit 1
    fi
    GCCV=$(grep -oE 'GCC_[0-9]+(\.[0-9]+)*' "$TMP/allversions.txt" | sort -uV | tail -n 1 || true)
    if [ -n "$GCCV" ] && [ "$(printf '%s\n' "$GCCV" GCC_7.0.0 | sort -V | tail -n 1)" != GCC_7.0.0 ]; then
        echo "make_release.sh: needs $GCCV of libgcc_s, newer than GCC 7's" >&2
        exit 1
    fi
    GLIBC=$(grep -oE 'GLIBC_[0-9]+\.[0-9]+' "$TMP/allversions.txt" | sort -uV | tail -n 1 || true)
    [ -n "$GLIBC" ] || { echo "make_release.sh: no GLIBC version found in the binaries' symbols" >&2; exit 1; }
    if [ "$(printf '%s\n' "$GLIBC" GLIBC_2.34 | sort -V | tail -n 1)" != GLIBC_2.34 ]; then
        echo "make_release.sh: needs $GLIBC, newer than glibc 2.34" >&2
        exit 1
    fi
fi
cp "$ROOT/pg/try.sh" "$ROOT/pg/install.sh" "$ROOT/pg/creek_env.sh" "$ROOT/pg/cookbook.sql" "$ROOT/LICENSE" "$ROOT/NOTICE" "$STAGE/"
PGVERS=$(cd "$STAGE/pg" && ls -d [0-9]* | sort -n | paste -sd ' ' | sed 's/ /, /g')
if [ "$STATIC" = 1 ]; then
    cat >"$STAGE/README.md" <<README
# creek $VERSION: graph queries on an NVIDIA GPU, over your PostgreSQL tables

## You need

- Linux on x86-64 with glibc ${GLIBC#GLIBC_} or newer (Ubuntu 22.04, Debian 12, RHEL 9 and newer)
- an NVIDIA GPU, Volta (sm_70) or newer, with the NVIDIA driver 525 or newer (\`nvidia-smi\` shows it)
- PostgreSQL $PGVERS (\`sudo apt install postgresql\` on Debian and Ubuntu; PGDG on RHEL)

Nothing else: no conda, no CUDA toolkit. libcudf, the CUDA runtime and libstdc++ are inside lib/libcreekdb.so.

## Three steps

1. Try it. A private server with a sample graph opens in psql; nothing is installed, and quitting removes it:

       ./try.sh

2. Install into your own PostgreSQL. try.sh and install.sh find it in /usr/lib/postgresql/<N>/bin
   or /usr/pgsql-<N>/bin by themselves (or give --pg-bin DIR). install.sh prints what to add:

       sudo ./install.sh
       # then: shared_preload_libraries = 'creek' in postgresql.conf, restart the server

3. In psql, map two tables (a node table keyed by id, a relationship table src -> dst) and ask:

       CREATE EXTENSION creek;
       SELECT creek.create_graph('g');
       SELECT creek.add_node_table('g', 'Person', 'person', 'id');
       SELECT creek.add_rel_table('g', 'KNOWS', 'knows', 'src', 'dst', 'Person', 'Person');
       SELECT creek.refresh('g');
       SELECT * FROM creek.cypher('g', \$\$ MATCH (a:Person)-[:KNOWS*1..2]->(b) WHERE a.id = 42 RETURN count(DISTINCT b) AS n \$\$);

Problems, questions: https://github.com/graphuofm/CreekDB/issues
(docs/install.md has a troubleshooting list:
https://github.com/graphuofm/CreekDB/blob/main/docs/install.md#troubleshooting)

## Also in here

    ./try.sh < cookbook.sql                 # one statement for each kind of question creek answers
    CREEK_GPU_MB=2048 ./try.sh              # let the creek worker use 2 GiB of GPU memory (default 1 GiB)
    bin/creekdb                             # the shell: an in-memory graph database (no line editing)
    sudo ./install.sh --uninstall           # remove creek from the server again

This build has machine code for $ARCH. Vector indexes are exact at every size here: CAGRA, the
approximate index for large tables, needs cuVS (the conda tarball). Details:
https://github.com/graphuofm/CreekDB/blob/main/docs/install.md
README
else
    cp "$ROOT/conda/creek-runtime.yml" "$STAGE/environment.yml"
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
fi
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
