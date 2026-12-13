#!/usr/bin/env bash
# The creek worker's TopMemoryContext does not grow with the requests it answers. PostgreSQL 17 and
# older leave TopMemoryContext current after a transaction ends; the worker ends its own on every
# request, so without switching back each request's allocations stayed there for good.
# Through pg/try.sh, after a warm-up, four phases, each followed by a report of the worker's memory
# contexts (pg_log_backend_memory_contexts, read back from the server log):
#   single   600 creek.cypher calls, one at a time (serve_one, cypher_graph)
#   status   300 creek.worker_status() calls (status_json, sweep_graphs)
#   refresh  20 creek.refresh calls (sweep_graphs, then do_refresh)
#   batch    8 sessions x 60 calls with parameters at once (serve_batch; at least one batch must form)
#   creek_pg_memory_test.sh <PostgreSQL bin dir> <build dir>
set -u
PGBIN=${1:-$HOME/miniforge3/envs/creekdb-pg/bin}
BUILD=${2:?build directory}
HERE=$(cd "$(dirname "$0")" && pwd)
if [ ! -x "$PGBIN/postgres" ]; then
    echo "SKIP: no PostgreSQL server in $PGBIN"
    exit 77
fi
TMP=$(mktemp -d "${TMPDIR:-/tmp}/creek_pgtest.XXXXXX") || exit 1
trap 'case $TMP in */creek_pgtest.??????) find "$TMP" -depth -delete ;; esac' EXIT
. "$HERE/creek_pg_server.sh"
PGBIN=$(creek_test_pgbin "$PGBIN" "$BUILD" "$TMP") || { echo "FAIL: cannot clone the PostgreSQL env"; exit 1; }
# The batch phase: run by psql's \! in the shell try.sh's psql started (PGBIN, TMPDIR in its environment);
# try.sh's server directory is the one creek_try.* in TMPDIR.
for i in $(seq 60); do
    echo "SELECT count(*) FROM creek.cypher('g', 'MATCH (a:Person)-[:KNOWS]->(b) WHERE a.id = \$s RETURN b.id', '{\"s\": $((i % 7 + 1))}');"
done >"$TMP/batch.sql"
cat >"$TMP/batch.sh" <<'SH'
S=$(echo "$TMPDIR"/creek_try.*)
for n in 1 2 3 4 5 6 7 8; do
    "$PGBIN/psql" -X -q -h "$S" -U creek -d postgres -f "$TMPDIR/batch.sql" >/dev/null 2>"$TMPDIR/batch.$n.err" &
done
wait
SH
OUT=$(PGBIN=$PGBIN TMPDIR=$TMP "$HERE/../try.sh" "$BUILD" 2>&1 <<'SQL'
\pset tuples_only on
\pset format unaligned
SELECT (creek.worker_status()->>'pid')::int AS pid \gset
-- pg_log_backend_memory_contexts only signals the worker: wait until its n-th report is in the log.
CREATE FUNCTION pg_temp.wait_reports(n int) RETURNS void LANGUAGE plpgsql AS $$
DECLARE k int;
BEGIN
    FOR i IN 1..300 LOOP
        SELECT count(*) INTO k
        FROM regexp_matches(pg_read_file(current_setting('unix_socket_directories') || '/server.log'),
                            'TopMemoryContext: \d+ total', 'g');
        EXIT WHEN k >= n;
        PERFORM pg_sleep(0.1);
    END LOOP;
END $$;
-- Warm-up: every kind of request once or a few times (plans, engine caches, first allocations).
DO $$ BEGIN FOR i IN 1..100 LOOP
    PERFORM count(*) FROM creek.cypher('g', $q$ MATCH (a:Person)-[:KNOWS]->(b) WHERE a.id = 42 RETURN b.id, b.name $q$);
    PERFORM creek.worker_status();
END LOOP; END $$;
SELECT creek.refresh('g') IS NOT NULL AS refreshed;
\! bash "$TMPDIR/batch.sh"
SELECT (creek.worker_status()->>'batches')::bigint AS batches0 \gset
SELECT pg_log_backend_memory_contexts(:pid);
SELECT pg_temp.wait_reports(1);
DO $$ BEGIN FOR i IN 1..600 LOOP
    PERFORM count(*) FROM creek.cypher('g', $q$ MATCH (a:Person)-[:KNOWS]->(b) WHERE a.id = 42 RETURN b.id, b.name $q$);
END LOOP; END $$;
SELECT pg_log_backend_memory_contexts(:pid);
SELECT pg_temp.wait_reports(2);
DO $$ BEGIN FOR i IN 1..300 LOOP PERFORM creek.worker_status(); END LOOP; END $$;
SELECT pg_log_backend_memory_contexts(:pid);
SELECT pg_temp.wait_reports(3);
DO $$ BEGIN FOR i IN 1..20 LOOP PERFORM creek.refresh('g'); END LOOP; END $$;
SELECT pg_log_backend_memory_contexts(:pid);
SELECT pg_temp.wait_reports(4);
\! bash "$TMPDIR/batch.sh"
SELECT pg_log_backend_memory_contexts(:pid);
SELECT pg_temp.wait_reports(5);
SELECT 'batches ' || ((creek.worker_status()->>'batches')::bigint - :batches0);
SELECT 'top_used ' || string_agg(m[1], ' ')
FROM regexp_matches(pg_read_file(current_setting('unix_socket_directories') || '/server.log'),
                    'TopMemoryContext: \d+ total in \d+ blocks; \d+ free \(\d+ chunks\); (\d+) used', 'g') AS m;
SQL
)
fail() { echo "FAIL: $1"; printf '%s\n' "$OUT" | tail -n 40; exit 1; }
cat "$TMP"/batch.*.err 2>/dev/null | grep -m 3 . && fail "a batch session failed"
LINE=$(printf '%s\n' "$OUT" | grep '^top_used ') || fail "no memory context report"
BATCHES=$(printf '%s\n' "$OUT" | sed -n 's/^batches //p')
set -- ${LINE#top_used }
[ $# -eq 5 ] || fail "expected five reports, got: $LINE"
[ "${BATCHES:-0}" -gt 0 ] || fail "the batch phase formed no batch (batches: ${BATCHES:-none})"
# Without the fix (PostgreSQL 14): single +624 KB, status +312 KB, refresh +5.4 KB, batch +289 KB; with it,
# +0 each. The limits leave some slack for caches that fill once; the smallest leak they catch is the
# limit over the phase's requests: about 55 bytes per query (single, 32 KB / 600), 110 per status call,
# 70 per batched query (480) and 100 per refresh (2 KB / 20). Smaller leaks pass unnoticed.
RESULT="memory: worker TopMemoryContext bytes used:"
BAD=
prev=$1
shift
for phase in single status refresh batch; do
    RESULT="$RESULT $phase $(printf '%+d' $(($1 - prev)))"
    LIMIT=32768
    [ "$phase" = refresh ] && LIMIT=2048
    [ $(($1 - prev)) -lt "$LIMIT" ] || BAD="$BAD $phase"
    prev=$1
    shift
done
[ -z "$BAD" ] || fail "TopMemoryContext of the worker grew in:$BAD ($RESULT)"
echo "$RESULT (batches formed: $BATCHES)"
