#!/usr/bin/env bash
# creek_pg end-to-end test: a private PostgreSQL server (unix socket only, in a mktemp -d directory)
# with creek preloaded; maps two tables as a graph, refreshes it into the GPU worker and checks
# Cypher answers against plain SQL joins in the same server, plus the privilege and RLS refusals.
# Also prints the round-trip time of a small query (median of 20) and the refresh time.
#
#   creek_pg_test.sh <postgres bindir> <creek build tree with lib/ and share/extension/>
# Exit 77 (skipped) when PostgreSQL is not installed.
set -u
PGBIN=${1:-$HOME/miniforge3/envs/creekdb-pg/bin}
CREEK=${2:-}
if [ ! -x "$PGBIN/initdb" ] || [ ! -x "$PGBIN/pg_ctl" ]; then
    echo "SKIP: no PostgreSQL server in $PGBIN (conda env creekdb-pg)"
    exit 77
fi
if [ -z "$CREEK" ] || [ ! -f "$CREEK/lib/creek.so" ]; then
    echo "FAIL: creek.so not found under '$CREEK'"
    exit 1
fi
CREEK=$(cd "$CREEK" && pwd)

WORK=$(mktemp -d "${TMPDIR:-/tmp}/creek_pg.XXXXXX") || exit 1
DATA="$WORK/data"
STARTED=0
cleanup() {
    if [ "$STARTED" = 1 ]; then
        "$PGBIN/pg_ctl" -D "$DATA" -m fast -w -t 60 stop >/dev/null 2>&1 ||
            "$PGBIN/pg_ctl" -D "$DATA" -m immediate -w stop >/dev/null 2>&1
    fi
    # Remove only the directory mktemp made, and only if it still looks like it.
    case "$WORK" in
        */creek_pg.??????) [ -d "$WORK" ] && find "$WORK" -depth -delete ;;
    esac
}
trap cleanup EXIT
trap 'exit 1' INT TERM

fail() {
    echo "FAIL: $*"
    echo "---- server log (tail) ----"
    tail -n 60 "$WORK/server.log" 2>/dev/null
    exit 1
}

"$PGBIN/initdb" -D "$DATA" -U creek_admin --auth=trust --no-sync -E UTF8 --locale=C >"$WORK/initdb.log" 2>&1 ||
    { cat "$WORK/initdb.log"; fail "initdb"; }
cat >>"$DATA/postgresql.conf" <<EOF
listen_addresses = ''
unix_socket_directories = '$WORK'
port = 5432
shared_preload_libraries = 'creek'
dynamic_library_path = '$CREEK/lib:\$libdir'
extension_control_path = '$CREEK/share:\$system'
creek.database = 'postgres'
creek.gpu_memory_mb = 1024
creek.host_memory_mb = 1024
fsync = off
EOF
"$PGBIN/pg_ctl" -D "$DATA" -l "$WORK/server.log" -w -t 60 start >/dev/null || fail "server start"
STARTED=1

PSQL=("$PGBIN/psql" -X -q -h "$WORK" -p 5432 -U creek_admin -d postgres -v ON_ERROR_STOP=1)

"${PSQL[@]}" >"$WORK/test.out" 2>&1 <<'SQL'
\set QUIET 1
\pset tuples_only on
\pset format unaligned
SET client_min_messages = notice;
CREATE EXTENSION creek;

CREATE TABLE person(id bigint PRIMARY KEY, name text, age int);
CREATE TABLE knows(src bigint, dst bigint, since int);
-- 200 people (every 37th without an age), 3 edges each minus self loops, plus parallel edges.
INSERT INTO person
SELECT i, 'p' || lpad(i::text, 3, '0'), CASE WHEN i % 37 = 0 THEN NULL ELSE 18 + (i * 7) % 60 END
FROM generate_series(1, 200) i;
INSERT INTO knows
SELECT i, d, 2000 + (i + j) % 20
FROM generate_series(1, 200) i, generate_series(1, 3) j, LATERAL (SELECT ((i * 31 + j * 17) % 200) + 1 AS d) x
WHERE d <> i;
INSERT INTO knows SELECT src, dst, since + 1 FROM knows WHERE src % 50 = 0;
SELECT format('graph: %s people, %s edges', (SELECT count(*) FROM person), (SELECT count(*) FROM knows)) AS info \gset
\echo :info

SELECT creek.create_graph('g');
SELECT creek.add_node_table('g', 'Person', 'public.person', 'id');
SELECT creek.add_rel_table('g', 'KNOWS', 'public.knows', 'src', 'dst', 'Person', 'Person');

SELECT clock_timestamp() AS t0 \gset
SELECT creek.refresh('g') AS refresh \gset
SELECT round(extract(epoch FROM clock_timestamp() - :'t0'::timestamptz) * 1000, 1) AS refresh_ms \gset
\echo refresh: :refresh
\echo refresh_round_trip_ms: :refresh_ms

-- Compares two queries as multisets of rows; fails on any difference or an empty answer.
CREATE FUNCTION pg_temp.check(label text, cypher_side text, sql_side text) RETURNS text
LANGUAGE plpgsql AS $f$
DECLARE na bigint; nb bigint; diff bigint;
BEGIN
    EXECUTE format('SELECT count(*) FROM (%s) x', cypher_side) INTO na;
    EXECUTE format('SELECT count(*) FROM (%s) x', sql_side) INTO nb;
    EXECUTE format('SELECT count(*) FROM (((%s) EXCEPT ALL (%s)) UNION ALL ((%s) EXCEPT ALL (%s))) x',
                   cypher_side, sql_side, sql_side, cypher_side) INTO diff;
    IF na <> nb OR diff <> 0 OR na = 0 THEN
        RAISE EXCEPTION '% FAILED: cypher % rows, sql % rows, % rows differ', label, na, nb, diff;
    END IF;
    RETURN format('PASS %s (%s rows)', label, na);
END $f$;

-- Expects the statement to fail with a message matching the pattern.
CREATE FUNCTION pg_temp.expect_error(label text, stmt text, pattern text) RETURNS text
LANGUAGE plpgsql AS $f$
BEGIN
    BEGIN
        EXECUTE stmt;
    EXCEPTION WHEN others THEN
        IF SQLERRM ~ pattern THEN
            RETURN format('PASS %s: %s', label, SQLERRM);
        END IF;
        RAISE EXCEPTION '% FAILED: wrong error: %', label, SQLERRM;
    END;
    RAISE EXCEPTION '% FAILED: no error', label;
END $f$;

SELECT pg_temp.check('1-hop',
  $q$SELECT (r->>'src')::bigint, (r->>'dst')::bigint, (r->>'since')::int FROM creek.cypher('g',
     $c$MATCH (a:Person)-[k:KNOWS]->(b:Person) RETURN a.id AS src, b.id AS dst, k.since AS since$c$) r$q$,
  $q$SELECT src, dst, since FROM knows$q$);

SELECT pg_temp.check('2-hop count per node',
  $q$SELECT r->>'a.name', (r->>'n')::bigint FROM creek.cypher('g',
     $c$MATCH (a:Person)-[:KNOWS]->(b)-[:KNOWS]->(c) RETURN a.name, count(*) AS n ORDER BY a.name$c$) r$q$,
  $q$SELECT a.name, count(*) FROM person a JOIN knows k1 ON k1.src = a.id JOIN knows k2 ON k2.src = k1.dst
     GROUP BY a.name$q$);

-- ORDER BY survives the trip: positions of the Cypher rows equal the SQL order.
SELECT pg_temp.check('2-hop ORDER BY',
  $q$SELECT ord, r->>'a.name' FROM creek.cypher('g',
     $c$MATCH (a:Person)-[:KNOWS]->(b)-[:KNOWS]->(c) RETURN a.name, count(*) AS n ORDER BY a.name$c$)
     WITH ORDINALITY AS t(r, ord)$q$,
  $q$SELECT row_number() OVER (ORDER BY name COLLATE "C"), name FROM
     (SELECT DISTINCT a.name FROM person a JOIN knows k1 ON k1.src = a.id JOIN knows k2 ON k2.src = k1.dst) s$q$);

SELECT pg_temp.check('property filter',
  $q$SELECT (r->>'a')::bigint, (r->>'b')::bigint FROM creek.cypher('g',
     $c$MATCH (a:Person)-[:KNOWS]->(b:Person) WHERE b.age > 40 AND a.name STARTS WITH 'p1' RETURN a.id AS a, b.id AS b$c$) r$q$,
  $q$SELECT a.id, b.id FROM person a JOIN knows k ON k.src = a.id JOIN person b ON b.id = k.dst
     WHERE b.age > 40 AND a.name LIKE 'p1%'$q$);

SELECT pg_temp.check('aggregation',
  $q$SELECT (r->>'age')::int, (r->>'n')::bigint, (r->>'s')::bigint, (r->>'lo')::bigint,
            round((r->>'av')::numeric, 4) FROM creek.cypher('g',
     $c$MATCH (a:Person)-[k:KNOWS]->(b:Person)
        RETURN b.age AS age, count(*) AS n, sum(k.since) AS s, min(a.id) AS lo, avg(k.since) AS av$c$) r$q$,
  $q$SELECT b.age, count(*), sum(k.since), min(a.id), round(avg(k.since), 4)
     FROM person a JOIN knows k ON k.src = a.id JOIN person b ON b.id = k.dst GROUP BY b.age$q$);

SELECT pg_temp.check('NULL properties',
  $q$SELECT (r->>'id')::bigint, r->>'name', r ? 'age' AND r->'age' = 'null'::jsonb FROM creek.cypher('g',
     $c$MATCH (p:Person) WHERE p.age IS NULL RETURN p.id AS id, p.name AS name, p.age AS age$c$) r$q$,
  $q$SELECT id, name, true FROM person WHERE age IS NULL$q$);

-- Engine errors arrive as ERRORs with the engine's message.
SELECT pg_temp.expect_error('engine error',
  $q$SELECT * FROM creek.cypher('g', 'MATCH (a:Nope) RETURN a')$q$, '^creek: .*Nope');
SELECT pg_temp.expect_error('unknown graph',
  $q$SELECT * FROM creek.cypher('nograph', 'RETURN 1')$q$, 'does not exist');
SELECT creek.create_graph('g2');
SELECT creek.add_node_table('g2', 'Person', 'public.person', 'id');
SELECT pg_temp.expect_error('graph not refreshed',
  $q$SELECT * FROM creek.cypher('g2', 'MATCH (p:Person) RETURN count(*)')$q$, 'not loaded');

-- Privileges: SELECT on every mapped table is required.
CREATE ROLE reader;
GRANT SELECT ON person TO reader;
SET ROLE reader;
SELECT pg_temp.expect_error('no SELECT on a mapped table',
  $q$SELECT * FROM creek.cypher('g', 'MATCH (p:Person) RETURN count(*)')$q$, 'permission denied for table knows');
SELECT pg_temp.expect_error('no SELECT: refresh',
  $q$SELECT creek.refresh('g')$q$, 'permission denied for table knows');
RESET ROLE;
GRANT SELECT ON knows TO reader;
SET ROLE reader;
SELECT pg_temp.check('reader with SELECT',
  $q$SELECT (r->>'n')::bigint FROM creek.cypher('g', $c$MATCH (p:Person) RETURN count(*) AS n$c$) r$q$,
  $q$SELECT count(*) FROM person$q$);
RESET ROLE;

-- Row-level security is refused, for every role.
ALTER TABLE knows ENABLE ROW LEVEL SECURITY;
SELECT pg_temp.expect_error('row-level security',
  $q$SELECT * FROM creek.cypher('g', 'MATCH (p:Person) RETURN count(*)')$q$, 'row-level security');
SELECT pg_temp.expect_error('row-level security: refresh',
  $q$SELECT creek.refresh('g')$q$, 'row-level security');
ALTER TABLE knows DISABLE ROW LEVEL SECURITY;

-- Freshness is explicit: a new edge shows after refresh.
INSERT INTO knows VALUES (1, 2, 1999);
SELECT pg_temp.check('before refresh: old snapshot',
  $q$SELECT (r->>'n')::bigint FROM creek.cypher('g', $c$MATCH ()-[k:KNOWS]->() RETURN count(*) AS n$c$) r$q$,
  $q$SELECT count(*) - 1 FROM knows$q$);
SELECT creek.refresh('g') AS refresh2 \gset
\echo second refresh: :refresh2
SELECT pg_temp.check('after refresh',
  $q$SELECT (r->>'src')::bigint, (r->>'dst')::bigint, (r->>'since')::int FROM creek.cypher('g',
     $c$MATCH (a:Person)-[k:KNOWS]->(b:Person) RETURN a.id AS src, b.id AS dst, k.since AS since$c$) r$q$,
  $q$SELECT src, dst, since FROM knows$q$);

-- Round trip of one small query: median of 20 after one warm-up.
DO $$
DECLARE t0 timestamptz; ms float8[] := '{}'; med float8; lo float8; hi float8;
BEGIN
    FOR i IN 0..20 LOOP
        t0 := clock_timestamp();
        PERFORM * FROM creek.cypher('g', 'MATCH (a:Person)-[:KNOWS]->(b:Person) WHERE a.id = 7 RETURN b.name');
        IF i > 0 THEN
            ms := ms || (extract(epoch FROM clock_timestamp() - t0) * 1000)::float8;
        END IF;
    END LOOP;
    SELECT percentile_cont(0.5) WITHIN GROUP (ORDER BY x), min(x), max(x) INTO med, lo, hi FROM unnest(ms) x;
    RAISE NOTICE 'small query round trip ms: median % min % max % (n=20)', round(med::numeric, 3),
        round(lo::numeric, 3), round(hi::numeric, 3);
END $$;
SELECT creek.worker_status() AS status \gset
\echo worker_status: :status

-- A worker that exits is restarted (bgw_restart_time 5 s); requests wait for it, and the graph must
-- be refreshed again because the GPU copy lived in the old process.
SELECT pg_terminate_backend((creek.worker_status()->>'pid')::int) AS terminated \gset
SELECT pg_temp.expect_error('after worker restart',
  $q$SELECT * FROM creek.cypher('g', 'MATCH (p:Person) RETURN count(*)')$q$, 'not loaded');
SELECT creek.refresh('g') IS NOT NULL AS refreshed \gset
SELECT pg_temp.check('refreshed after restart',
  $q$SELECT (r->>'n')::bigint FROM creek.cypher('g', $c$MATCH (p:Person) RETURN count(*) AS n$c$) r$q$,
  $q$SELECT count(*) FROM person$q$);
SELECT format('worker restarted: pid %s', creek.worker_status()->>'pid') AS info \gset
\echo :info
\echo ALL CHECKS PASSED
SQL
STATUS=$?
grep -v '^$' "$WORK/test.out"
[ "$STATUS" = 0 ] || fail "SQL script (exit $STATUS)"
grep -q "ALL CHECKS PASSED" "$WORK/test.out" || fail "did not reach the end"
echo "creek_pg: PASS"
