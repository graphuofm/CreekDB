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
        for pair in "lib:share" "lib/postgresql:share/postgresql" "lib:../../../share/postgresql/$major" "lib64/pgsql:share/pgsql"; do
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

# The PostgreSQL installations of the distribution and PGDG packages (bin directories): Debian and
# Ubuntu put them in /usr/lib/postgresql/<major>/bin, PGDG's RPMs in /usr/pgsql-<major>/bin, neither on
# PATH. CREEK_PG_SEARCH_ROOT, for the tests, is put in front of those paths.
creek_package_servers() {
    local d
    for d in "${CREEK_PG_SEARCH_ROOT:-}"/usr/lib/postgresql/*/bin "${CREEK_PG_SEARCH_ROOT:-}"/usr/pgsql-*/bin; do
        [ -x "$d/postgres" ] && echo "$d"
    done
    return 0
}

# Whether PostgreSQL major version $1 is one creek is built for.
creek_pg_supported() {
    case ${1:-} in 1[4-8]) return 0 ;; esac
    return 1
}

# Every server of creek_package_servers, of any version, as lines "<major> <bin directory>", oldest first.
creek_found_servers() {
    local d m
    creek_package_servers | while read -r d; do
        m=$(creek_pg_major "$d" 2>/dev/null || true)
        echo "${m:-?} $d"
    done | sort -n -k1,1
}

# Those of creek_found_servers of PostgreSQL 14 to 18.
creek_supported_servers() {
    local m d
    creek_found_servers | while read -r m d; do
        if creek_pg_supported "$m"; then echo "$m $d"; fi
    done
}

# Whether the server in bin directory $1, PostgreSQL $2, is running as a cluster's server. Where
# pg_lsclusters exists (Debian, Ubuntu) it alone answers: a cluster of that version online. Elsewhere
# a process of account $3 (default postgres) whose command line is `$1/postgres ... -D <dir> ...`, as
# systemd and pg_ctl start it, but not `--single`, not pg_upgrade's (`-b`), and not try.sh's own
# server (a data directory in a creek_try.XXXXXX directory).
creek_server_running() {
    local bin=$1 major=$2 user=${3:-postgres}
    if command -v pg_lsclusters >/dev/null 2>&1; then
        pg_lsclusters -h 2>/dev/null | awk -v m="$major" '$1 == m && $4 ~ /^online/ { f = 1 } END { exit !f }'
        return
    fi
    ps -eo user:64=,args= 2>/dev/null | awk -v p="$bin/postgres" -v u="$user" '
        $1 != u { next }
        {
            args = $0; sub(/^[^ ]+ +/, "", args)
            if (args != p && index(args, p " ") != 1) next
            n = split(args, w, " "); data = ""; bad = 0
            for (i = 2; i <= n; i++) {
                if (w[i] == "--single" || w[i] == "-b" || w[i] == "--boot" || w[i] ~ /^--check/) bad = 1
                if (w[i] == "-D" && i < n) data = w[i + 1]
                else if (w[i] ~ /^-D./) data = substr(w[i], 3)
            }
            if (!bad && data != "" && data !~ /\/creek_try\.[A-Za-z0-9]+\//) f = 1
        }
        END { exit !f }'
}

# What to tell a user who has no PostgreSQL creek can use; $1 is the script's name.
creek_no_postgres_help() {
    local found
    found=$(creek_package_servers | while read -r d; do echo "  $d: $("$d/postgres" --version 2>/dev/null)"; done)
    {
        echo "$1: no PostgreSQL 14 to 18 found (on PATH, in /usr/lib/postgresql/*/bin or /usr/pgsql-*/bin)."
        [ -z "$found" ] || printf 'Found only versions creek does not support:\n%s\n' "$found"
        creek_install_postgres_commands
    } >&2
}
creek_install_postgres_commands() {
    cat <<'TEXT'
Install one, then run me again:
  Debian, Ubuntu:              sudo apt install postgresql
  RHEL, Rocky, Alma 9 (PGDG):  sudo dnf install -y https://download.postgresql.org/pub/repos/yum/reporpms/EL-$(rpm -E %rhel)-x86_64/pgdg-redhat-repo-latest.noarch.rpm && sudo dnf -qy module disable postgresql && sudo dnf install -y postgresql17-server
TEXT
}

# What the NVIDIA driver and GPUs look like, as lines "fatal <message>" (creek cannot run: every GPU
# nvidia-smi lists is older than sm_70) or "warning <message>" (no driver found, or one older than
# 525: CUDA's forward-compatibility package can make an older driver work, and nvidia-smi can be
# missing where libcuda is not); nothing when all looks right or nothing can be told. From nvidia-smi
# (at most 10 s), else the kernel module's version file (CREEK_PROC_DRIVER, for the tests), else
# whether ldconfig knows libcuda.so.1. The engine checks again when it starts.
creek_gpu_problem() {
    local file=${CREEK_PROC_DRIVER:-/proc/driver/nvidia/version} version= caps= cap best=0 n names ldc
    if command -v nvidia-smi >/dev/null 2>&1; then
        version=$(timeout 10 nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null || true)
        version=${version%%$'\n'*}
        caps=$(timeout 10 nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null || true)
    elif [ -r "$file" ]; then
        version=$(grep -oE '[0-9]{3,}\.[0-9]+(\.[0-9]+)?' "$file" || true)
        version=${version%%$'\n'*}
    elif [ -e /usr/lib/wsl/lib/libcuda.so.1 ]; then
        return 0 # WSL: the driver is Windows's, and there is no version file
    else
        ldc=$(command -v ldconfig || echo /sbin/ldconfig)
        if [ -x "$ldc" ] && "$ldc" -p 2>/dev/null | grep -c 'libcuda\.so\.1' >/dev/null; then
            return 0 # the driver's library is there, its tools are not
        fi
        echo "warning no NVIDIA driver found (no nvidia-smi, no $file, no libcuda.so.1). creek runs on an NVIDIA GPU (sm_70 or newer) with the NVIDIA driver 525 or newer; install the driver of your Linux distribution and check with nvidia-smi."
        return 0
    fi
    n=${version%%.*}
    if [ -n "$n" ] && [ "$n" -eq "$n" ] 2>/dev/null && [ "$n" -lt 525 ]; then
        echo "warning the NVIDIA driver is $version, older than the 525 creek needs (CUDA 12); unless CUDA's forward-compatibility package is installed, update the driver."
    fi
    for cap in $caps; do
        cap=${cap/./}
        [ "$cap" -eq "$cap" ] 2>/dev/null && [ "$cap" -gt "$best" ] && best=$cap
    done
    if [ -n "$caps" ] && [ "$best" -gt 0 ] && [ "$best" -lt 70 ]; then
        names=$(timeout 10 nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || true)
        echo "fatal the GPU is of architecture sm_$best (${names%%$'\n'*}); creek needs sm_70 (Volta) or newer, as RAPIDS does."
    fi
    return 0
}

# Reports creek_gpu_problem for script $1 on stderr; exit status 1 after a fatal problem, unless $2 is
# "warn" (install.sh: the files can go onto a machine without a usable GPU).
creek_report_gpu() {
    local line status=0
    while IFS= read -r line; do
        case $line in
        fatal\ *)
            if [ "${2:-}" = warn ]; then
                echo "$1: warning: ${line#fatal }" >&2
            else
                echo "$1: ${line#fatal }" >&2
                status=1
            fi
            ;;
        warning\ *) echo "$1: warning: ${line#warning }" >&2 ;;
        esac
    done < <(creek_gpu_problem)
    return $status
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
