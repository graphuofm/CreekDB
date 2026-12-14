#!/usr/bin/env bash
# Try creek without installing anything: starts a private PostgreSQL server with creek loaded and a
# small sample graph, opens psql, and stops the server and removes its files when psql exits.
#
#   pg/try.sh [build dir]            default: build/release (built with -DCREEKDB_BUILD_PG=ON)
#   ./try.sh                         in an unpacked release tarball (docs/install.md): that tree
#
# Env: PGBIN        directory of initdb, pg_ctl, psql and postgres of PostgreSQL 14 to 18 (default: in a
#                   release tree the PostgreSQL on PATH, else the newest of /usr/lib/postgresql/<N>/bin
#                   (Debian, Ubuntu) and /usr/pgsql-<N>/bin (PGDG); in a checkout the conda env creekdb-pg)
#      CREEK_GPU_MB GPU memory the creek worker may use, in MiB (default 1024)
#
# The server listens on a unix socket inside its own temporary directory only: no TCP port, and no
# other user of the machine can connect. Nothing is written into the PostgreSQL installation: before
# PostgreSQL 18 (no extension_control_path) the server runs from a private copy of its layout in that
# directory whose share/extension also holds creek's files (creek_env.sh, creek_private_prefix).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
. "$HERE/creek_env.sh"
if [ "$(id -u)" = 0 ]; then
    echo "try.sh: run me as an ordinary user, not as root (PostgreSQL refuses to run as root); nothing is installed" >&2
    exit 1
fi
CONDA_PG=${CREEKDB_CONDA_ROOT:-$HOME/miniforge3}/envs/creekdb-pg/bin
# Without PGBIN: initdb on PATH if its PostgreSQL is 14 to 18, else the newest PostgreSQL 14 to 18
# of the distribution or PGDG packages (not on PATH), else the conda env creekdb-pg.
find_pgbin() {
    local found d m
    if command -v initdb >/dev/null 2>&1; then
        d=$(dirname "$(command -v initdb)")
        m=$(creek_pg_major "$d" 2>/dev/null || true)
        if creek_pg_supported "$m"; then
            echo "$d"
            return
        fi
        echo "try.sh: the PostgreSQL on PATH ($d) is $("$d/postgres" --version 2>/dev/null || echo "without postgres");" \
            "creek needs 14 to 18, so looking in /usr/lib/postgresql/*/bin and /usr/pgsql-*/bin" >&2
    fi
    found=$(creek_supported_servers | tail -n 1)
    if [ -n "$found" ]; then
        echo "try.sh: found PostgreSQL ${found%% *} in ${found#* } (the newest installed; PGBIN=<bin directory> picks another)" >&2
        echo "${found#* }"
    elif [ -x "$CONDA_PG/initdb" ]; then
        echo "$CONDA_PG"
    else
        creek_no_postgres_help try.sh
        echo "Or set PGBIN to its bin directory (the one with initdb and postgres)." >&2
        return 1
    fi
}
if [ -f "$HERE/pg/share/extension/creek.control" ]; then
    # A release tree: pg/<major>/lib/creek.so for each PostgreSQL version, libcreekdb and its plug-ins in lib.
    BUILD=${1:-$HERE}
    [ -n "${PGBIN:-}" ] || PGBIN=$(find_pgbin) || exit 1
else
    BUILD=${1:-$HERE/../build/release}
    PGBIN=${PGBIN:-$CONDA_PG}
    [ -x "$PGBIN/initdb" ] || PGBIN=$(find_pgbin) || exit 1
fi
GPU_MB=${CREEK_GPU_MB:-1024}

for f in initdb pg_ctl psql postgres; do
    [ -x "$PGBIN/$f" ] || {
        echo "try.sh: no $PGBIN/$f; put PostgreSQL's bin directory (14 to 18) on PATH or set PGBIN to it" >&2
        exit 1
    }
done
REALBIN=$(dirname "$(readlink -f "$PGBIN/postgres")")
MAJOR=$(creek_pg_major "$REALBIN")
case $MAJOR in
1[4-9] | [2-9][0-9]) ;;
*) echo "try.sh: creek needs PostgreSQL 14 or newer; $PGBIN/postgres is $("$PGBIN/postgres" --version)" >&2; exit 1 ;;
esac
echo "try.sh: using $("$PGBIN/postgres" --version) in $PGBIN" >&2
# creek.so for this version: pg/<major>/lib; in a build directory pg/lib holds the one for
# CREEKDB_PG_CONFIG (PostgreSQL refuses to start with a creek.so of another version, and says so).
LIBDIR=$BUILD/pg/$MAJOR/lib
if [ ! -f "$LIBDIR/creek.so" ]; then
    if [ -f "$HERE/pg/share/extension/creek.control" ] || [ ! -f "$BUILD/pg/lib/creek.so" ]; then
        HAVE=
        for f in "$BUILD"/pg/[0-9]*/lib/creek.so; do
            [ -f "$f" ] && HAVE="$HAVE $(basename "$(dirname "$(dirname "$f")")")"
        done
        echo "try.sh: $PGBIN/postgres is $("$PGBIN/postgres" --version); $BUILD has creek for PostgreSQL${HAVE:- (none)}" >&2
        exit 1
    fi
    LIBDIR=$BUILD/pg/lib
fi
[ -f "$BUILD/pg/share/extension/creek.control" ] ||
    { echo "try.sh: no $BUILD/pg/share/extension/creek.control; build creek first (see README.md, \"Build from source\")" >&2; exit 1; }
if [ "$MAJOR" -lt 18 ]; then
    creek_pg_dirs "$REALBIN" || {
        echo "try.sh: cannot tell where $PGBIN/postgres keeps its libraries and share files (or its pg_config is of another version)" >&2
        exit 1
    }
fi
BUILD=$(cd "$BUILD" && pwd)
LIBDIR=$(cd "$LIBDIR" && pwd)
# The engine creek.so loads. A release tree's creek.so finds lib/libcreekdb.so by itself (RPATH), and
# libcreekdb finds RAPIDS in lib/rapids (linked here to the conda env's lib) or through the server's own
# search path; a build directory's engine is named here and knows its conda env.
ENGINE_SETTING=
ENGINE=$BUILD/lib/libcreekdb.so
if [ ! -e "$ENGINE" ]; then
    ENGINE=$BUILD/libcreekdb.so
    [ -e "$ENGINE" ] || { echo "try.sh: no $ENGINE" >&2; exit 1; }
    ENGINE_SETTING="creek.engine_library = '$ENGINE'"
    BUILD_ENV=${CREEKDB_CONDA_ROOT:-$HOME/miniforge3}/envs/creekdb
    if creek_engine_self_contained "$ENGINE"; then
        RAPIDS=
    else
        [ -e "$BUILD_ENV/lib/libcudf.so" ] || { echo "try.sh: no $BUILD_ENV/lib/libcudf.so (the build's conda env)" >&2; exit 1; }
        RAPIDS=$(readlink -f "$BUILD_ENV/lib")
    fi
elif creek_engine_self_contained "$ENGINE"; then
    RAPIDS= # the self-contained engine: nothing to find
else
    RAPIDS=$(creek_rapids_dir "$PGBIN")
    if [ -z "$RAPIDS" ]; then
        echo "try.sh: no RAPIDS libraries (libcudf.so); activate the conda env of environment.yml" >&2
        exit 1
    fi
    if [ "$(readlink -f "$PGBIN/../lib")" != "$RAPIDS" ] && [ "$(readlink -f "$BUILD/lib/rapids")" != "$RAPIDS" ]; then
        ln -sfn "$RAPIDS" "$BUILD/lib/rapids" || { echo "try.sh: cannot link $BUILD/lib/rapids to $RAPIDS" >&2; exit 1; }
    fi
fi
SERVER_LIBPATH=$(creek_server_libpath "$REALBIN" "$RAPIDS")
creek_report_gpu try.sh || exit 1

WORK=$(mktemp -d "${TMPDIR:-/tmp}/creek_try.XXXXXX")
STARTED=0
cleanup() {
    [ "$STARTED" = 1 ] && "$PGBIN/pg_ctl" -D "$WORK/data" -m fast -w stop >/dev/null 2>&1
    # Remove only the directory mktemp made above.
    case $WORK in */creek_try.??????) find "$WORK" -depth -delete ;; esac
}
trap cleanup EXIT

# Before 18: the server runs from a private layout whose share/extension holds creek's files.
SERVER=$REALBIN/postgres
if [ "$MAJOR" -lt 18 ]; then
    SERVER=$(creek_private_prefix "$WORK/p" "$REALBIN" \
        "$BUILD"/pg/share/extension/creek.control "$BUILD"/pg/share/extension/creek--*.sql) ||
        { echo "try.sh: cannot set up the private copy of $PGBIN/postgres's layout in $WORK/p" >&2; exit 1; }
    "$SERVER" --version >/dev/null 2>&1 || {
        echo "try.sh: cannot run the copy of postgres in $WORK/p (is ${TMPDIR:-/tmp} mounted noexec?);" \
            "set TMPDIR to a directory where programs may run" >&2
        exit 1
    }
fi
"$PGBIN/initdb" -D "$WORK/data" -U creek --auth=trust --no-sync -E UTF8 --locale=C >"$WORK/initdb.log" 2>&1 ||
    { cat "$WORK/initdb.log" >&2; exit 1; }
cat >>"$WORK/data/postgresql.conf" <<CONF
listen_addresses = ''
unix_socket_directories = '$WORK'
shared_preload_libraries = 'creek'
dynamic_library_path = '$LIBDIR:\$libdir'
$([ "$MAJOR" -ge 18 ] && echo "extension_control_path = '$BUILD/pg/share:\$system'")
$ENGINE_SETTING
creek.gpu_memory_mb = $GPU_MB
CONF
# A server not from a conda env runs with the RAPIDS env's lib first (creek_env.sh says why).
env ${SERVER_LIBPATH:+"LD_LIBRARY_PATH=$SERVER_LIBPATH${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"} "$PGBIN/pg_ctl" -p "$SERVER" -D "$WORK/data" -l "$WORK/server.log" -w start >/dev/null ||
    { tail -n 20 "$WORK/server.log" >&2; exit 1; }
STARTED=1
PSQL=("$PGBIN/psql" -X -h "$WORK" -U creek -d postgres)
if [ "$MAJOR" -lt 18 ]; then
    # A server built by conda cannot move (its paths are fixed at install time): it reads its own
    # share directory whatever the program's place. That works only if creek is installed there.
    SHARE=$("${PSQL[@]}" -Atc "SELECT setting FROM pg_catalog.pg_config WHERE name = 'SHAREDIR'")
    if [ "$(readlink -f "$SHARE")" != "$(realpath -m "$(dirname "$SERVER")/$CREEK_PG_RELSHARE")" ]; then
        for f in "$BUILD"/pg/share/extension/creek.control "$BUILD"/pg/share/extension/creek--*.sql; do
            cmp -s "$f" "$SHARE/extension/$(basename "$f")" || {
                echo "try.sh: $PGBIN/postgres (PostgreSQL $MAJOR) reads extensions only from $SHARE/extension," \
                    "even when run from a copy, and creek is not installed there or differs from this build's; install it (install.sh)" \
                    "or use PostgreSQL 18" >&2
                exit 1
            }
        done
    fi
fi
# 2,000 persons and 20,000 "knows" edges, the same every time. A friendship holds from `since`; a
# third of them ended (`until`), the rest still hold: the graph's valid time.
"${PSQL[@]}" -q -v ON_ERROR_STOP=1 >/dev/null <<'SQL' || { tail -n 20 "$WORK/server.log" >&2; exit 1; }
CREATE EXTENSION creek;
SELECT setseed(0.42);
CREATE TABLE person AS
    SELECT id, 'person ' || id AS name, 18 + (random() * 60)::int AS age FROM generate_series(1, 2000) AS id;
ALTER TABLE person ADD PRIMARY KEY (id);
CREATE TABLE knows AS
    SELECT src, dst, since,
           CASE WHEN (src + dst) % 3 = 0 THEN since + 30 + (src * 7 + dst * 13) % 1500 END AS until
    FROM (SELECT 1 + (random() * 1999)::int AS src, 1 + (random() * 1999)::int AS dst,
                 date '2015-01-01' + (random() * 3650)::int AS since
          FROM generate_series(1, 20000)) AS k;
SELECT creek.create_graph('g');
SELECT creek.add_node_table('g', 'Person', 'person', 'id');
SELECT creek.add_rel_table('g', 'KNOWS', 'knows', 'src', 'dst', 'Person', 'Person',
                           valid_from => 'since', valid_to => 'until');
SELECT creek.refresh('g');
SQL

cat <<'TEXT'

creek is running on a sample graph "g": tables person (2,000 rows) and knows (20,000 rows).
Some queries to paste:

  -- how many persons are within two steps of person 42?
  SELECT * FROM creek.cypher('g',
    $$ MATCH (a:Person)-[:KNOWS*1..2]->(b) WHERE a.id = $id RETURN count(DISTINCT b) AS n $$,
    '{"id": 42}');

  -- the shortest path from person 1 to person 2
  SELECT * FROM creek.cypher('g',
    $$ MATCH p = (a:Person)-[:KNOWS* SHORTEST 1..10]->(b:Person)
       WHERE a.id = 1 AND b.id = 2 RETURN length(p) AS hops $$);

  -- PageRank, top 5
  SELECT * FROM creek.cypher('g',
    $$ CALL page_rank('g') RETURN node.id AS id, rank ORDER BY rank DESC LIMIT 5 $$);

  -- the graph as it was on a day: friendships of person 42 that held then
  SELECT * FROM creek.cypher('g',
    $$ MATCH (a:Person)-[k:KNOWS]->(b) AT VALID TIME date($day) WHERE a.id = $id RETURN count(*) AS friends $$,
    '{"id": 42, "day": "2019-06-30"}');

After changing the tables, run SELECT creek.refresh('g'); to bring the GPU copy up to date.
\q quits; the server stops and its files are removed.

TEXT
"${PSQL[@]}" || true
