#!/usr/bin/env bash
# Installs creek from this unpacked release tree into a PostgreSQL 14 to 18 that is already installed
# (a distribution or PGDG package, a conda env, your own build):
#
#   ./install.sh [--pg-bin DIR | --pg-config FILE] [--rapids DIR] [--pg-user NAME]
#   ./install.sh --uninstall [--pg-bin DIR | --pg-config FILE]
#
#   --pg-bin DIR     the server's bin directory (the one with `postgres`); default: of `postgres` on
#                    PATH, /usr/lib/postgresql/*/bin and /usr/pgsql-*/bin, the only one, else the only
#                    one running, if it is 14 to 18 (with --uninstall: the only one that has creek;
#                    a conda env's on PATH and such packages beside it: name one)
#   --pg-config FILE that server's pg_config
#   --rapids DIR     the lib directory with libcudf.so & co. (the conda env of environment.yml);
#                    default: the server's own lib if it has them, else $CONDA_PREFIX/lib. Not used by
#                    the self-contained tree (creek-*-static.tar.gz, lib/self-contained), whose engine has
#                    libcudf, the CUDA runtime and libstdc++ inside it
#   --pg-user NAME   the account the server runs as (default postgres), for the checks run as root
#
# Puts, for the server's major version:
#   <pkglibdir>/creek.so                     the creek.so built for that version
#   <pkglibdir>/creekdb/                     libcreekdb and its plug-ins (creek.so looks there: RPATH);
#                                            plug-ins there that this tree lacks (an earlier install's)
#                                            are removed
#   <pkglibdir>/creekdb/rapids -> DIR        a link to the RAPIDS libraries (libcreekdb looks there); not
#                                            for the self-contained tree
#   <sharedir>/extension/creek.control, creek--*.sql
# and prints what to add to postgresql.conf. It changes no setting and restarts nothing. Files are
# replaced by renaming new copies over them, so a running server keeps the ones it has loaded.
# A system PostgreSQL's directories belong to root: run it with sudo (and, but for the self-contained
# tree, --rapids, as sudo drops CONDA_PREFIX).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
. "$HERE/creek_env.sh"
die() { echo "install.sh: $*" >&2; exit 1; }
warn() { echo "install.sh: warning: $*" >&2; }

BIN= PGCONFIG= RAPIDS_ARG= UNINSTALL=0 PGUSER_ARG=
while [ $# -gt 0 ]; do
    case $1 in
    --pg-bin) BIN=${2:?--pg-bin needs a directory}; shift ;;
    --pg-config) PGCONFIG=${2:?--pg-config needs a file}; shift ;;
    --rapids) RAPIDS_ARG=${2:?--rapids needs a directory}; shift ;;
    --pg-user) PGUSER_ARG=${2:?--pg-user needs a name}; shift ;;
    --uninstall) UNINSTALL=1 ;;
    -h | --help) sed -n '2,30p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) die "unknown argument $1 (--help)" ;;
    esac
    shift
done
[ -z "$BIN" ] || [ -z "$PGCONFIG" ] || die "give --pg-bin or --pg-config, not both"
[ -f "$HERE/pg/share/extension/creek.control" ] && [ -e "$HERE/lib/libcreekdb.so" ] ||
    die "run me from an unpacked release tree (pg/, lib/ next to me)"

# 1. The server: its bin directory, version, library and share directories.
if [ -n "$PGCONFIG" ]; then
    BIN=$("$PGCONFIG" --bindir)
elif [ -z "$BIN" ]; then
    mapfile -t PACKAGES < <(creek_package_servers)
    ONPATH=$(command -v postgres || true)
    ONPATH_MAJOR=
    [ -z "$ONPATH" ] || ONPATH_MAJOR=$(creek_pg_major "$(dirname "$ONPATH")" 2>/dev/null || true)
    # Every server found, of any version: "<major> <bin directory>" (the one on PATH first).
    ALL=()
    [ -z "$ONPATH" ] || ALL+=("${ONPATH_MAJOR:-?} $(dirname "$ONPATH")")
    while read -r line; do
        [ -n "$line" ] || continue
        [ -n "$ONPATH" ] && [ "$(readlink -f "${line#* }/postgres")" = "$(readlink -f "$ONPATH")" ] && continue
        ALL+=("$line")
    done < <(creek_found_servers)
    # The list for a message: one line for each server, $1 says what to show for each.
    server_list() {
        local f out=
        for f in "${ALL[@]}"; do
            out="$out
  --pg-bin ${f#* }    PostgreSQL ${f%% *}$("$1" "$f")"
        done
        echo "$out"
    }
    running_note() { if creek_server_running "${1#* }" "${1%% *}" "${PGUSER_ARG:-postgres}"; then echo ", running"; else echo ", not running"; fi; }
    creek_note() { if has_creek "${1#* }"; then echo ", has creek"; else echo ", no creek"; fi; }
    has_creek() { (creek_pg_dirs "$(dirname "$(readlink -f "$1/postgres")")" && [ -e "$CREEK_PG_LIBDIR/creek.so" ]); }
    if [ "$UNINSTALL" = 1 ]; then
        # Only from a server that has creek: never guess among others (one may still preload it).
        WITH=()
        for f in "${ALL[@]}"; do has_creek "${f#* }" && WITH+=("$f"); done
        [ ${#ALL[@]} -gt 0 ] || die "no PostgreSQL found; name the one to remove creek from with --pg-bin DIR"
        [ ${#WITH[@]} -gt 0 ] || { echo "install.sh: creek is not installed in any PostgreSQL found; nothing removed:$(server_list creek_note)"; exit 0; }
        [ ${#WITH[@]} -eq 1 ] || die "creek is installed in more than one PostgreSQL; name the one to remove it from:$(server_list creek_note)"
        BIN=${WITH[0]#* }
        echo "install.sh: removing creek from PostgreSQL ${WITH[0]%% *} in $BIN (the only one that has it)"
    elif [ -n "$ONPATH" ] && [ -d "$(dirname "$(readlink -f "$ONPATH")")/../conda-meta" ]; then
        BIN=$(dirname "$ONPATH")
        # Most likely the PostgreSQL 18 of creek's own conda env, activated for RAPIDS.
        [ ${#PACKAGES[@]} -eq 0 ] ||
            die "the postgres on PATH is a conda env's ($ONPATH); name the server to install into with --pg-bin: ${PACKAGES[*]}"
        echo "install.sh: installing into the PostgreSQL of conda env $(cd "$BIN/.." && pwd) (the postgres on PATH)"
    elif [ -n "$ONPATH" ] && creek_pg_supported "$ONPATH_MAJOR" && [ ${#ALL[@]} -eq 1 ]; then
        BIN=$(dirname "$ONPATH")
        echo "install.sh: installing into PostgreSQL $ONPATH_MAJOR, $ONPATH (the postgres on PATH; --pg-bin picks another)"
    else
        # The only server installed, else the only one running: of any version, so that a running
        # server creek cannot serve is never passed over for an idle one.
        if [ -n "$ONPATH" ] && ! creek_pg_supported "$ONPATH_MAJOR"; then
            echo "install.sh: the postgres on PATH ($ONPATH) is PostgreSQL ${ONPATH_MAJOR:-?}; creek needs 14 to 18, so looking in /usr/lib/postgresql/*/bin and /usr/pgsql-*/bin too"
        fi
        if [ ${#ALL[@]} -eq 0 ]; then
            creek_no_postgres_help install.sh
            echo "Or name it with --pg-bin DIR (the directory of postgres)." >&2
            exit 1
        fi
        if [ ${#ALL[@]} -eq 1 ]; then
            CHOSEN=${ALL[0]} WHY="the only one installed" WHICH="the only PostgreSQL installed"
        else
            RUNNING=()
            for f in "${ALL[@]}"; do
                creek_server_running "${f#* }" "${f%% *}" "${PGUSER_ARG:-postgres}" && RUNNING+=("$f")
            done
            [ ${#RUNNING[@]} -eq 1 ] ||
                die "several PostgreSQL installations and $([ ${#RUNNING[@]} -eq 0 ] && echo none || echo more than one) of them running; name the one to install into:$(server_list running_note)"
            CHOSEN=${RUNNING[0]} WHY="the one running" WHICH="the PostgreSQL running"
        fi
        if ! creek_pg_supported "${CHOSEN%% *}"; then
            echo "install.sh: $WHICH is ${CHOSEN%% *} (${CHOSEN#* }); creek needs 14 to 18, so it is not installed there." >&2
            if [ -n "$(creek_supported_servers)" ] || { [ -n "$ONPATH" ] && creek_pg_supported "$ONPATH_MAJOR"; }; then
                echo "Name another server with --pg-bin:$(server_list running_note)" >&2
            else
                creek_install_postgres_commands >&2
            fi
            exit 1
        fi
        BIN=${CHOSEN#* }
        echo "install.sh: found PostgreSQL ${CHOSEN%% *} in $BIN ($WHY; --pg-bin picks another)"
    fi
fi
[ -x "$BIN/postgres" ] || die "no $BIN/postgres"
# Only a warning here: the files can go onto a machine without a usable GPU.
[ "$UNINSTALL" = 1 ] || creek_report_gpu install.sh warn
BIN=$(dirname "$(readlink -f "$BIN/postgres")")
MAJOR=$(creek_pg_major "$BIN")
[ "$UNINSTALL" = 1 ] || [ -f "$HERE/pg/$MAJOR/lib/creek.so" ] ||
    die "$BIN/postgres is $("$BIN/postgres" --version); this release has creek for PostgreSQL $(cd "$HERE/pg" && ls -d [0-9]* | tr '\n' ' ')"
rc=0
creek_pg_dirs "$BIN" "$PGCONFIG" || rc=$?
[ "$rc" != 2 ] || die "${PGCONFIG:-$BIN/pg_config} is of another version than $BIN/postgres ($("$BIN/postgres" --version))"
[ "$rc" = 0 ] || die "cannot tell where $BIN/postgres keeps its libraries and share files; give --pg-config"
LIBDIR=$CREEK_PG_LIBDIR
EXTDIR=$CREEK_PG_SHAREDIR/extension
ENGINE_DIR=$LIBDIR/creekdb
if [ "$UNINSTALL" = 1 ] && [ ! -e "$LIBDIR/creek.so" ] && [ ! -e "$EXTDIR/creek.control" ] && [ ! -d "$ENGINE_DIR" ]; then
    echo "install.sh: creek is not installed in PostgreSQL $MAJOR ($BIN); nothing removed"
    exit 0
fi

if [ ! -w "$LIBDIR" ] || [ ! -w "$EXTDIR" ]; then
    if [ -n "$PGCONFIG" ]; then CMD=(sudo "$0" --pg-config "$PGCONFIG"); else CMD=(sudo "$0" --pg-bin "$BIN"); fi
    [ -z "$PGUSER_ARG" ] || CMD+=(--pg-user "$PGUSER_ARG")
    if [ "$UNINSTALL" = 1 ]; then
        CMD+=(--uninstall)
    else
        R=${RAPIDS_ARG:-$(creek_engine_self_contained "$HERE/lib/libcreekdb.so" || creek_rapids_dir "$BIN")}
        [ -z "$R" ] || CMD+=(--rapids "$R")
    fi
    die "$LIBDIR and $EXTDIR belong to $(stat -c %U "$LIBDIR"); run as that user or root:
    $(printf '%q ' "${CMD[@]}")"
fi

if [ "$UNINSTALL" = 1 ]; then
    # Also the temporary copies an interrupted install may have left (.<name>.creek-new.XXXXXX).
    rm -f "$LIBDIR/creek.so" "$LIBDIR"/.creek.so.creek-new.* "$EXTDIR/creek.control" "$EXTDIR"/creek--*.sql \
        "$EXTDIR"/.creek.control.creek-new.* "$EXTDIR"/.creek--*.sql.creek-new.*
    if [ -d "$ENGINE_DIR" ]; then
        rm -f "$ENGINE_DIR"/libcreekdb* "$ENGINE_DIR"/.libcreekdb*.creek-new.* "$ENGINE_DIR/rapids"
        rmdir "$ENGINE_DIR" || die "$ENGINE_DIR holds files creek did not put there; left it"
    fi
    echo "creek removed from PostgreSQL $MAJOR ($BIN). Remove 'creek' from shared_preload_libraries"
    echo "before the server's next start (DROP EXTENSION creek first, if a database still has it)."
    exit 0
fi

# 2. The RAPIDS libraries the engine needs (none for the self-contained engine).
if creek_engine_self_contained "$HERE/lib/libcreekdb.so"; then
    [ -z "$RAPIDS_ARG" ] || warn "this engine is self-contained; --rapids $RAPIDS_ARG is not used"
    RAPIDS=
elif [ -n "$RAPIDS_ARG" ]; then
    [ -e "$RAPIDS_ARG/libcudf.so" ] || die "no libcudf.so in $RAPIDS_ARG"
    RAPIDS=$(readlink -f "$RAPIDS_ARG")
else
    RAPIDS=$(creek_rapids_dir "$BIN")
    [ -n "$RAPIDS" ] || die "no RAPIDS libraries (libcudf.so): create the conda env of environment.yml, activate it
and run me again, or name its lib directory with --rapids DIR"
fi

# 3. Copy. Each file is written under a temporary name in its directory and renamed over the old one:
#    a running server has the old creek.so and engine mapped, and overwriting them in place would
#    change the code under it (SIGBUS, or a mix of old and new).
put() {
    local tmp
    tmp=$(mktemp "$(dirname "$2")/.$(basename "$2").creek-new.XXXXXX")
    if ! cp "$1" "$tmp" || ! chmod "$3" "$tmp" || ! mv -f "$tmp" "$2"; then
        rm -f "$tmp"
        die "cannot put $2"
    fi
}
mkdir -p "$ENGINE_DIR"
chmod 0755 "$ENGINE_DIR"
for f in "$HERE"/lib/libcreekdb*; do
    if [ -L "$f" ]; then
        ln -sfn "$(readlink "$f")" "$ENGINE_DIR/$(basename "$f")"
    else
        put "$f" "$ENGINE_DIR/$(basename "$f")" 0755
    fi
done
# Plug-ins an earlier install put here that this tree does not have (the conda tarball's libcreekdb_cuvs.so
# under the self-contained engine, say): removed, so the engine cannot load a plug-in of another build.
for f in "$ENGINE_DIR"/libcreekdb_*.so; do
    [ -e "$f" ] || [ -L "$f" ] || continue
    [ -e "$HERE/lib/$(basename "$f")" ] || rm -f "$f"
done
if [ -z "$RAPIDS" ] || [ "$(readlink -f "$LIBDIR")" = "$RAPIDS" ]; then
    rm -f "$ENGINE_DIR/rapids"	# self-contained, or the server's own lib has RAPIDS (a conda env with both)
else
    ln -sfn "$RAPIDS" "$ENGINE_DIR/rapids"
fi
put "$HERE/pg/$MAJOR/lib/creek.so" "$LIBDIR/creek.so" 0755
for f in "$HERE/pg/share/extension/creek.control" "$HERE"/pg/share/extension/creek--*.sql; do
    put "$f" "$EXTDIR/$(basename "$f")" 0644
done

cat <<TEXT
creek installed into PostgreSQL $MAJOR ($BIN):
  $LIBDIR/creek.so
  $ENGINE_DIR/          (the engine$([ -L "$ENGINE_DIR/rapids" ] && echo "; rapids -> $RAPIDS"))
  $EXTDIR/creek.control, creek--*.sql

Next, in the cluster's postgresql.conf (or with ALTER SYSTEM), then restart the server:
  shared_preload_libraries = 'creek'    # keep any libraries already listed there, comma-separated
  creek.database = 'postgres'           # the database whose tables creek reads (this is the default)
  creek.gpu_memory_mb = 1024            # GPU memory of the creek worker, MiB (this is the default)
Then, in that database: CREATE EXTENSION creek;
TEXT
LIBPATH=$(creek_server_libpath "$BIN" "$RAPIDS")
if [ -n "$LIBPATH" ]; then
    cat <<TEXT

This server is not from a conda env: start it with the RAPIDS env's lib first on its library path,
  LD_LIBRARY_PATH=$LIBPATH
or the creek worker cannot load the engine ("GLIBCXX_3.4.32 not found", "OPENSSL_3.2.0 not found":
the engine needs newer C++ and OpenSSL libraries than the server loads from the system):
  Debian, Ubuntu:  add the line  LD_LIBRARY_PATH = '$LIBPATH'
                   to /etc/postgresql/$MAJOR/<cluster>/environment
  other systemd:   systemctl edit <the server's unit>, then under [Service]:
                   Environment=LD_LIBRARY_PATH=$LIBPATH
  pg_ctl:          LD_LIBRARY_PATH=$LIBPATH pg_ctl -D <data directory> start
TEXT
fi

# 4. Run as root: can the server's account reach the RAPIDS libraries (a home directory of mode 0750
#    stops it), and can anyone but root change them (they run inside the server)?
if [ "$(id -u)" = 0 ]; then
    if [ "$(stat -c %u "$LIBDIR")" != 0 ]; then
        echo
        echo "install.sh: note: $LIBDIR belongs to $(stat -c %U "$LIBDIR"), but the files just put there belong to root."
    fi
    PGUSER_NAME=${PGUSER_ARG:-postgres}
    if [ -n "$LIBPATH" ] || [ -L "$ENGINE_DIR/rapids" ]; then
        if id "$PGUSER_NAME" >/dev/null 2>&1; then
            d=$RAPIDS
            while :; do
                runuser -u "$PGUSER_NAME" -- test -x "$d" ||
                    { warn "the server's account $PGUSER_NAME cannot enter $d, so it cannot load the RAPIDS libraries in $RAPIDS; put the conda env where it can (e.g. /opt, owned by root) or give --pg-user"; break; }
                [ "$d" = / ] && break
                d=$(dirname "$d")
            done
            runuser -u "$PGUSER_NAME" -- test -r "$RAPIDS/libcudf.so" ||
                warn "the server's account $PGUSER_NAME cannot read $RAPIDS/libcudf.so"
        else
            warn "no account $PGUSER_NAME; give the server's account with --pg-user to check it can read $RAPIDS"
        fi
        # The server runs these libraries: only root should be able to change them or their directories.
        PLACE="put the env in a root-owned place with root-owned files (docs/install.md)"
        d=$RAPIDS
        while :; do
            if [ "$(stat -c %u "$d")" != 0 ]; then
                warn "$d belongs to $(stat -c %U "$d"), not root, and the server will run the libraries in $RAPIDS: $PLACE"
                break
            fi
            if [ -n "$(find "$d" -maxdepth 0 -perm /022 ! -perm -1000)" ]; then
                warn "$d is writable by its group or by everyone, and the server will run the libraries in $RAPIDS: $PLACE"
                break
            fi
            [ "$d" = / ] && break
            d=$(dirname "$d")
        done
        f=$(find -L "$RAPIDS" -maxdepth 1 -name '*.so*' \( ! -uid 0 -o -perm /022 \) -print -quit 2>/dev/null || true)
        [ -z "$f" ] || warn "$f (and maybe more libraries in $RAPIDS) is not owned by root or is writable by others: $PLACE"
    fi
fi
