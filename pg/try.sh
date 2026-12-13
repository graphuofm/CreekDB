#!/usr/bin/env bash
# Try creek without installing anything: starts a private PostgreSQL server with creek loaded and a
# small sample graph, opens psql, and stops the server and removes its files when psql exits.
#
#   pg/try.sh [build dir]            default: build/release (built with -DCREEKDB_BUILD_PG=ON)
#   ./try.sh                         in an unpacked release tarball (docs/install.md): that tree
#
# Env: PGBIN        directory of initdb, pg_ctl and psql of PostgreSQL 18 (default: in a release
#                   tree the PostgreSQL on PATH, in a checkout the conda env creekdb-pg)
#      CREEK_GPU_MB GPU memory the creek worker may use, in MiB (default 1024)
#
# The server listens on a unix socket inside its own temporary directory only: no TCP port, and no
# other user of the machine can connect.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
CONDA_PG=${CREEKDB_CONDA_ROOT:-$HOME/miniforge3}/envs/creekdb-pg/bin
if [ -f "$HERE/pg/lib/creek.so" ]; then
    # A release tree: creek.so in pg/lib, libcreekdb and its plug-ins in lib.
    BUILD=${1:-$HERE}
    PGBIN=${PGBIN:-$(dirname "$(command -v initdb 2>/dev/null || echo "$CONDA_PG/initdb")")}
else
    BUILD=${1:-$HERE/../build/release}
    PGBIN=${PGBIN:-$CONDA_PG}
    [ -x "$PGBIN/initdb" ] || PGBIN=$(dirname "$(command -v initdb 2>/dev/null || echo "$CONDA_PG/initdb")")
fi
GPU_MB=${CREEK_GPU_MB:-1024}

for f in "$BUILD/pg/lib/creek.so" "$BUILD/pg/share/extension/creek.control"; do
    [ -f "$f" ] || { echo "try.sh: no $f; build creek first (see README.md, \"Try it\")" >&2; exit 1; }
done
for f in initdb pg_ctl psql postgres; do
    [ -x "$PGBIN/$f" ] || {
        echo "try.sh: no $PGBIN/$f; activate the conda env with PostgreSQL 18 or set PGBIN to its bin directory" >&2
        exit 1
    }
done
case $("$PGBIN/postgres" --version) in
*" 18."* | *" 18") ;;
*) echo "try.sh: creek is built for PostgreSQL 18, but $PGBIN/postgres is $("$PGBIN/postgres" --version)" >&2; exit 1 ;;
esac
BUILD=$(cd "$BUILD" && pwd)
# The engine creek.so loads. A release tree's creek.so finds lib/libcreekdb.so by itself (RPATH), as it
# does in a server configured by hand (docs/install.md); a build directory's is named here.
ENGINE_SETTING=
if [ ! -e "$BUILD/lib/libcreekdb.so" ]; then
    [ -e "$BUILD/libcreekdb.so" ] || { echo "try.sh: no $BUILD/libcreekdb.so" >&2; exit 1; }
    ENGINE_SETTING="creek.engine_library = '$BUILD/libcreekdb.so'"
fi

WORK=$(mktemp -d "${TMPDIR:-/tmp}/creek_try.XXXXXX")
STARTED=0
cleanup() {
    [ "$STARTED" = 1 ] && "$PGBIN/pg_ctl" -D "$WORK/data" -m fast -w stop >/dev/null 2>&1
    # Remove only the directory mktemp made above.
    case $WORK in */creek_try.??????) find "$WORK" -depth -delete ;; esac
}
trap cleanup EXIT

"$PGBIN/initdb" -D "$WORK/data" -U creek --auth=trust --no-sync -E UTF8 --locale=C >"$WORK/initdb.log" 2>&1 ||
    { cat "$WORK/initdb.log" >&2; exit 1; }
cat >>"$WORK/data/postgresql.conf" <<CONF
listen_addresses = ''
unix_socket_directories = '$WORK'
shared_preload_libraries = 'creek'
dynamic_library_path = '$BUILD/pg/lib:\$libdir'
extension_control_path = '$BUILD/pg/share:\$system'
$ENGINE_SETTING
creek.gpu_memory_mb = $GPU_MB
CONF
"$PGBIN/pg_ctl" -D "$WORK/data" -l "$WORK/server.log" -w start >/dev/null ||
    { tail -n 20 "$WORK/server.log" >&2; exit 1; }
STARTED=1
PSQL=("$PGBIN/psql" -X -h "$WORK" -U creek -d postgres)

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
