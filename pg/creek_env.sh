# Shell functions shared by try.sh and install.sh (sourced, not run): which PostgreSQL a bin directory
# holds and where its directories are, a private copy of its layout, where the RAPIDS libraries are,
# and what the server's LD_LIBRARY_PATH must hold.

# The major version of the server in bin directory $1 (14, 15, ...), from `postgres --version`.
creek_pg_major() {
    "$1/postgres" --version | sed -n 's/^postgres (PostgreSQL) \([0-9][0-9]*\).*/\1/p'
}

# The directories of the server whose postgres is in $1 (a real path: the directory of
# `readlink -f .../postgres`); $2: its pg_config (default: $1/pg_config if there). Sets
#   CREEK_PG_LIBDIR, CREEK_PG_SHAREDIR     real paths of its pkglibdir and sharedir
#   CREEK_PG_BINDIR                        the bin directory it was built for (pg_config --bindir)
#   CREEK_PG_RELLIB, CREEK_PG_RELSHARE     pkglibdir and sharedir relative to that bin directory
# PostgreSQL finds its directories relative to where the postgres program is, keeping these relative
# paths (pg_config may print the paths of the build, not of this copy), so they are applied to $1.
# Without pg_config: the layouts PostgreSQL's own build and the common packages use. Exit status 1
# when nothing fits (no plpgsql there), 2 when pg_config belongs to another major version.
creek_pg_dirs() {
    local bin=$1 cfg=${2:-} major p pair lib share
    CREEK_PG_LIBDIR= CREEK_PG_SHAREDIR= CREEK_PG_BINDIR= CREEK_PG_RELLIB= CREEK_PG_RELSHARE=
    [ -n "$cfg" ] || { [ -x "$bin/pg_config" ] && cfg=$bin/pg_config; }
    major=$(creek_pg_major "$bin")
    if [ -n "$cfg" ]; then
        [ "$("$cfg" --version | sed -n 's/^PostgreSQL \([0-9][0-9]*\).*/\1/p')" = "$major" ] || return 2
        CREEK_PG_BINDIR=$("$cfg" --bindir)
        # -s: the paths as built, as the server compares them (it resolves no link in them).
        CREEK_PG_RELLIB=$(realpath -m -s --relative-to="$CREEK_PG_BINDIR" "$("$cfg" --pkglibdir)")
        CREEK_PG_RELSHARE=$(realpath -m -s --relative-to="$CREEK_PG_BINDIR" "$("$cfg" --sharedir)")
    else
        p=$bin/..
        for pair in "lib:share" "lib/postgresql:share/postgresql" "lib:../../../share/postgresql/$major"; do
            if [ -e "$p/${pair%%:*}/plpgsql.so" ] && [ -e "$p/${pair#*:}/extension/plpgsql.control" ]; then
                CREEK_PG_BINDIR=$bin
                CREEK_PG_RELLIB=../${pair%%:*} CREEK_PG_RELSHARE=../${pair#*:}
                break
            fi
        done
        [ -n "$CREEK_PG_BINDIR" ] || return 1
    fi
    lib=$(realpath -m "$bin/$CREEK_PG_RELLIB")
    share=$(realpath -m "$bin/$CREEK_PG_RELSHARE")
    # The directories must be this server's: plpgsql is in every installation.
    [ -e "$lib/plpgsql.so" ] && [ -e "$share/extension/plpgsql.control" ] || return 1
    CREEK_PG_LIBDIR=$lib CREEK_PG_SHAREDIR=$share
}

# A private copy of the layout of the server in $2 (after creek_pg_dirs), under directory $1: its own
# postgres program (a copy: PostgreSQL resolves links to find itself), its pkglibdir as a link, and a
# sharedir of links to the real one's entries whose extension/ also holds the files named after $2
# (they replace installed ones of the same name). Before PostgreSQL 18 a server reads extensions only
# from its sharedir; this way it reads ours without anything written into the installation. The copy
# sits at $1 + the bin directory it was built for, so that the relative paths come out the same.
# Prints the private postgres's path; exit status 1 when a step fails.
creek_private_prefix() {
    local root=$1 bin=$2 mbin mlib mshare f
    shift 2
    mbin=$root$CREEK_PG_BINDIR
    mkdir -p "$mbin" || return 1
    cp "$bin/postgres" "$mbin/postgres" || return 1
    mlib=$(realpath -m "$mbin/$CREEK_PG_RELLIB") || return 1
    mshare=$(realpath -m "$mbin/$CREEK_PG_RELSHARE") || return 1
    mkdir -p "$(dirname "$mlib")" "$mshare/extension" || return 1
    ln -s "$CREEK_PG_LIBDIR" "$mlib" || return 1
    for f in "$CREEK_PG_SHAREDIR"/*; do
        [ "$(basename "$f")" = extension ] || ln -s "$f" "$mshare/" || return 1
    done
    for f in "$CREEK_PG_SHAREDIR"/extension/*; do
        ln -s "$f" "$mshare/extension/" || return 1
    done
    for f in "$@"; do
        ln -sfn "$f" "$mshare/extension/" || return 1
    done
    echo "$mbin/postgres"
}

# The PostgreSQL installations of the distribution and PGDG packages (bin directories).
creek_package_servers() {
    local d
    for d in /usr/lib/postgresql/*/bin /usr/pgsql-*/bin; do
        [ -x "$d/postgres" ] && echo "$d"
    done
    return 0
}

# Whether the engine $1 (lib/libcreekdb.so of a release tree, or a build directory's libcreekdb.so) is the
# self-contained one (make_release.sh --static, CREEKDB_STATIC_DEPS): libcudf, the CUDA runtime and
# libstdc++ are inside it, so it needs no RAPIDS directory and no LD_LIBRARY_PATH.
creek_engine_self_contained() {
    local dir
    dir=$(dirname "$1")
    [ -e "$dir/self-contained" ] || grep -qsiE '^CREEKDB_STATIC_DEPS:BOOL=(ON|1|TRUE|YES|Y)$' "$dir/CMakeCache.txt"
}

# The directory with libcudf.so the engine is to use, or nothing: $CREEK_RAPIDS_LIB if set, else the
# server's own lib directory when it holds RAPIDS (a conda env with both), else the active conda env's.
creek_rapids_dir() {
    local d
    for d in "${CREEK_RAPIDS_LIB:-}" "$1/../lib" "${CONDA_PREFIX:+$CONDA_PREFIX/lib}"; do
        if [ -n "$d" ] && [ -e "$d/libcudf.so" ]; then
            readlink -f "$d"
            return
        fi
    done
}

# What the server's LD_LIBRARY_PATH must hold, or nothing: $2 (the RAPIDS directory) when the server
# in bin directory $1 is not from a conda env. The engine and RAPIDS are built against newer system
# libraries than distributions ship: libstdc++ of GCC 13 (GLIBCXX_3.4.32), OpenSSL 3.2 (libcurl). A
# distribution's server has loaded its own libstdc++ (through ICU) and libssl before creek starts, and
# the loader does not load a second copy of a library, so the engine fails to load ("GLIBCXX_3.4.32 not
# found", "OPENSSL_3.2.0 not found"). With the conda env's lib first on LD_LIBRARY_PATH, the server
# itself starts with those newer, backward-compatible copies. A conda server has them already.
creek_server_libpath() {
    [ -n "$2" ] || return 0
    [ -d "$1/../conda-meta" ] && return 0
    [ "$(readlink -f "$1/../lib")" = "$2" ] && return 0
    echo "$2"
}
