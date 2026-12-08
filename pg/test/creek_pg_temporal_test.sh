#!/usr/bin/env bash
# creek_pg temporal test: valid time on mapped tables (creek.add_*_table(..., valid_from, valid_to)).
# A private PostgreSQL server (unix socket only, in a mktemp -d directory, time zone not UTC on purpose).
#
#   T1  mapping checks: valid_to without valid_from, one column twice, a missing column, a type that
#       holds no time, two kinds in one table or one graph, the reserved names _valid_from / _valid_to
#   T2  refresh: the "time" entry; a NULL or infinite valid_from, a changed column type fail the refresh
#       and the old copy stays served; 'infinity' in valid_to is an open end
#   T3  snapshots equal plain SQL over the same tables: AT VALID TIME (nodes, one rel table, a pattern
#       over all tables with and without time, parameters, a list of times), DURING, THROUGHOUT,
#       SEQUENCED, VALID_FROM / VALID_TO; rows that end before they begin are in no snapshot
#   T4  time-respecting paths equal a brute-force recursive SQL query: T_REACH and T_EARLIEST on the
#       graph's temporal projection (two rel tables, two node tables) and on one rel table, T_SHORTEST,
#       the -[:KNOWS* TEMPORAL EARLIEST]-> pattern, T_DEGREE, T_EVOLUTION; every allowed T_* function runs
#   T5  what stays refused: defining or dropping projections, shortcuts, seeds from a file (also as a
#       parameter), session settings, writes, transaction time, the sampling functions
#   T6  roles: no SELECT on a mapped table (also column privileges only) -> refused; with SELECT ->
#       the same answers; a reader cannot refresh
#   T7  batches: 8 sessions held behind a refresh form one batch of snapshot queries with different
#       times, and one of T_REACH calls with different seeds; each gets its own answer
#   T8  graphs without valid time: no "time" entry, the same answers as before, no temporal projection;
#       on a graph with time a query without a time clause sees every row and the mapped columns keep
#       their types; a graph whose node tables cannot share a temporal projection is still served
#
#   creek_pg_temporal_test.sh <postgres bindir> <creek build tree with lib/ and share/extension/>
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

WORK=$(mktemp -d "${TMPDIR:-/tmp}/creek_pgt.XXXXXX") || exit 1
DATA="$WORK/data"
STARTED=0
cleanup() {
    # A failure while the holder session keeps its lock: close our fifo end and stop the server first
    # (that ends the psql children), only then wait for them.
    exec 4>&-
    if [ "$STARTED" = 1 ]; then
        "$PGBIN/pg_ctl" -D "$DATA" -m fast -w -t 60 stop >/dev/null 2>&1 ||
            "$PGBIN/pg_ctl" -D "$DATA" -m immediate -w stop >/dev/null 2>&1
    fi
    kill $(jobs -p) 2>/dev/null
    wait 2>/dev/null
    # Remove only the directory mktemp made, and only if it still looks like it.
    case "$WORK" in
        */creek_pgt.??????) [ -d "$WORK" ] && find "$WORK" -depth -delete ;;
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
max_connections = 40
shared_preload_libraries = 'creek'
dynamic_library_path = '$CREEK/lib:\$libdir'
extension_control_path = '$CREEK/share:\$system'
creek.database = 'postgres'
creek.gpu_memory_mb = 1024
creek.host_memory_mb = 1024
timezone = 'America/Chicago'
fsync = off
EOF
"$PGBIN/pg_ctl" -D "$DATA" -l "$WORK/server.log" -w -t 60 start >/dev/null || fail "server start"
STARTED=1

PSQL=("$PGBIN/psql" -X -q -h "$WORK" -p 5432 -d postgres)
ADMIN=("${PSQL[@]}" -U creek_admin -v ON_ERROR_STOP=1)

"${ADMIN[@]}" >"$WORK/test.out" 2>&1 <<'SQL'
\set QUIET 1
\pset tuples_only on
\pset format unaligned
SET client_min_messages = notice;
CREATE EXTENSION creek;

-- Persons join and some leave; KNOWS has a start and an end that is NULL, 'infinity', later, equal to
-- the start or before it; WORKS_AT has a start only (timestamp without time zone, read as UTC);
-- LIKES and Company have no time.
CREATE TABLE tperson(id bigint PRIMARY KEY, name text, joined timestamptz NOT NULL, left_at timestamptz);
INSERT INTO tperson
SELECT i, 'p' || i, timestamptz '2024-01-01 00:00:00+00' + ((i * 7) % 40) * interval '24 hours',
       CASE WHEN i % 7 = 0 THEN timestamptz '2024-01-01 00:00:00+00' + (200 + i) * interval '24 hours'
            WHEN i % 11 = 0 THEN 'infinity'::timestamptz END
FROM generate_series(1, 60) i;
CREATE TABLE tknows(src bigint, dst bigint, since timestamptz, until timestamptz, w int);
INSERT INTO tknows
SELECT i, d, s, CASE (i + j) % 6 WHEN 0 THEN s + ((i * j) % 90 + 1) * interval '24 hours'
                                 WHEN 1 THEN 'infinity'::timestamptz
                                 WHEN 2 THEN s - interval '72 hours'
                                 WHEN 3 THEN s END, (i + j) % 5 + 1
FROM generate_series(1, 60) i, generate_series(1, 4) j,
     LATERAL (SELECT ((i * 31 + j * 17) % 60) + 1 AS d,
                     timestamptz '2024-01-01 00:00:00+00' + ((i * 13 + j * 29) % 300) * interval '24 hours'
                         + ((i * j) % 24) * interval '1 hour' AS s) x
WHERE d <> i;
CREATE TABLE tcompany(cid text PRIMARY KEY, title text);
INSERT INTO tcompany SELECT 'c' || i, 'company ' || i FROM generate_series(1, 5) i;
CREATE TABLE tworks(person bigint, company text, started timestamp);
INSERT INTO tworks
SELECT i, 'c' || (i % 5 + 1), timestamp '2024-02-01 00:00:00' + (i * 3) * interval '24 hours'
FROM generate_series(1, 60) i WHERE i % 2 = 0;
CREATE TABLE tlikes(src bigint, dst bigint);
INSERT INTO tlikes SELECT i, (i % 60) + 1 FROM generate_series(1, 60) i WHERE i % 3 = 0;
SELECT format('data: %s persons, %s knows (%s open, %s infinity, %s empty or inverted), %s works_at, %s likes',
              (SELECT count(*) FROM tperson), count(*), count(*) FILTER (WHERE until IS NULL),
              count(*) FILTER (WHERE until = 'infinity'), count(*) FILTER (WHERE until <= since),
              (SELECT count(*) FROM tworks), (SELECT count(*) FROM tlikes)) FROM tknows;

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
-- A condition that must hold.
CREATE FUNCTION pg_temp.ok(label text, cond boolean, detail text DEFAULT '') RETURNS text
LANGUAGE plpgsql AS $f$
BEGIN
    IF cond IS NOT TRUE THEN
        RAISE EXCEPTION '% FAILED %', label, detail;
    END IF;
    RETURN format('PASS %s', label);
END $f$;
-- Runs a statement that must succeed and return at least `atleast` rows.
CREATE FUNCTION pg_temp.runs(label text, stmt text, atleast bigint DEFAULT 1) RETURNS text
LANGUAGE plpgsql AS $f$
DECLARE n bigint;
BEGIN
    EXECUTE format('SELECT count(*) FROM (%s) x', stmt) INTO n;
    IF n < atleast THEN
        RAISE EXCEPTION '% FAILED: % rows, expected at least %', label, n, atleast;
    END IF;
    RETURN format('PASS %s (%s rows)', label, n);
END $f$;

-- ---- T1: mapping checks ---------------------------------------------------------------------
CREATE TABLE tbad(id bigint PRIMARY KEY, started timestamptz, ended date, note text);
CREATE TABLE treserved(id bigint PRIMARY KEY, started timestamptz, _valid_from int);
CREATE TABLE tdated(src bigint, dst bigint, day date);
SELECT creek.create_graph('tg');
SELECT pg_temp.expect_error('T1 valid_to without valid_from',
  $q$SELECT creek.add_node_table('tg', 'Person', 'tperson', 'id', valid_to => 'left_at')$q$, 'valid_to needs valid_from');
SELECT pg_temp.expect_error('T1 one column twice',
  $q$SELECT creek.add_node_table('tg', 'Person', 'tperson', 'id', 'joined', 'joined')$q$, 'same column');
SELECT pg_temp.expect_error('T1 missing column',
  $q$SELECT creek.add_node_table('tg', 'Person', 'tperson', 'id', 'nope')$q$, 'has no column nope');
SELECT pg_temp.expect_error('T1 a text column holds no time',
  $q$SELECT creek.add_node_table('tg', 'Person', 'tperson', 'id', 'name')$q$, 'cannot hold a valid time');
SELECT pg_temp.expect_error('T1 two kinds in one table',
  $q$SELECT creek.add_node_table('tg', 'Bad', 'tbad', 'id', 'started', 'ended')$q$, 'both must be of one kind');
SELECT pg_temp.expect_error('T1 reserved names',
  $q$SELECT creek.add_node_table('tg', 'Bad', 'treserved', 'id', 'started')$q$, 'keeps those names for itself');
SELECT creek.add_node_table('tg', 'Person', 'tperson', 'id', valid_from => 'joined', valid_to => 'left_at');
SELECT creek.add_node_table('tg', 'Company', 'tcompany', 'cid');
SELECT creek.add_rel_table('tg', 'KNOWS', 'tknows', 'src', 'dst', 'Person', 'Person', valid_from => 'since', valid_to => 'until');
SELECT creek.add_rel_table('tg', 'WORKS_AT', 'tworks', 'person', 'company', 'Person', 'Company', valid_from => 'started');
SELECT creek.add_rel_table('tg', 'LIKES', 'tlikes', 'src', 'dst', 'Person', 'Person');
SELECT pg_temp.expect_error('T1 two kinds in one graph',
  $q$SELECT creek.add_rel_table('tg', 'MET', 'tdated', 'src', 'dst', 'Person', 'Person', valid_from => 'day')$q$,
  'a graph has one kind of time');
SELECT pg_temp.expect_error('T1 reserved names, table without time in a graph with time',
  $q$SELECT creek.add_node_table('tg', 'Bad', 'treserved', 'id')$q$, 'keeps those names for itself');
SELECT 'PASS T1 catalog: ' || string_agg(label || '=' || valid_from || '/' || coalesce(valid_to, '-'), ' ' ORDER BY label)
FROM (SELECT label, valid_from, valid_to FROM creek.node_tables WHERE graph = 'tg' AND valid_from IS NOT NULL
      UNION ALL SELECT label, valid_from, valid_to FROM creek.rel_tables WHERE graph = 'tg' AND valid_from IS NOT NULL) x;

-- ---- T2: refresh ----------------------------------------------------------------------------
SELECT creek.refresh('tg') AS refresh \gset
\echo refresh: :refresh
SELECT pg_temp.ok('T2 refresh reports the valid-time tables and the temporal projection',
  (:'refresh'::jsonb -> 'time') = '{"kind": "timestamp", "temporal_graph": "tg", "tables":
     {"KNOWS": ["since", "until"], "Person": ["joined", "left_at"], "WORKS_AT": ["started", null]}}'::jsonb);
SELECT pg_temp.runs('T2 SHOW_TEMPORAL_TABLES', $q$SELECT * FROM creek.cypher('tg', 'CALL SHOW_TEMPORAL_TABLES() RETURN *')$q$, 3);
-- A NULL start: the refresh fails, the copy read before stays served.
CREATE TEMP TABLE saved AS SELECT src, dst, since FROM tknows ORDER BY src, dst LIMIT 1;
UPDATE tknows k SET since = NULL FROM saved s WHERE k.src = s.src AND k.dst = s.dst;
SELECT pg_temp.expect_error('T2 NULL valid_from', $q$SELECT creek.refresh('tg')$q$, 'since of public.tknows is NULL in a row');
UPDATE tknows k SET since = '-infinity' FROM saved s WHERE k.src = s.src AND k.dst = s.dst;
SELECT pg_temp.expect_error('T2 infinite valid_from', $q$SELECT creek.refresh('tg')$q$, 'since of public.tknows holds an infinite value');
UPDATE tknows k SET since = s.since FROM saved s WHERE k.src = s.src AND k.dst = s.dst;
ALTER TABLE tworks ALTER COLUMN started TYPE text;
SELECT pg_temp.expect_error('T2 a valid-time column changed its type', $q$SELECT creek.refresh('tg')$q$, 'cannot hold a valid time');
ALTER TABLE tworks ALTER COLUMN started TYPE timestamp USING started::timestamp;
ALTER TABLE tworks RENAME COLUMN started TO began;
SELECT pg_temp.expect_error('T2 a valid-time column is gone', $q$SELECT creek.refresh('tg')$q$, 'has no column started');
ALTER TABLE tworks RENAME COLUMN began TO started;
SELECT pg_temp.check('T2 failed refreshes left the copy served',
  $q$SELECT (r->>'n')::bigint FROM creek.cypher('tg', 'MATCH ()-[k:KNOWS]->() RETURN count(*) AS n') r$q$,
  $q$SELECT count(*) FROM tknows$q$);
SELECT creek.refresh('tg') IS NOT NULL AS refreshed \gset

-- ---- T3: snapshots equal SQL ----------------------------------------------------------------
-- The SQL meaning of "in the graph at t": start <= t and (no end or t < end), for the relationship and
-- both its end nodes. 'infinity' is an end no t reaches; an end before the start is never reached.
CREATE FUNCTION pg_temp.person_at(t timestamptz) RETURNS SETOF tperson LANGUAGE sql AS
  $f$SELECT * FROM tperson WHERE joined <= t AND (left_at IS NULL OR t < left_at)$f$;
CREATE FUNCTION pg_temp.knows_at(t timestamptz) RETURNS SETOF tknows LANGUAGE sql AS
  $f$SELECT k.* FROM tknows k JOIN pg_temp.person_at(t) a ON a.id = k.src JOIN pg_temp.person_at(t) b ON b.id = k.dst
     WHERE k.since <= t AND (k.until IS NULL OR t < k.until)$f$;
CREATE FUNCTION pg_temp.works_at(t timestamptz) RETURNS SETOF tworks LANGUAGE sql AS
  $f$SELECT w.* FROM tworks w JOIN pg_temp.person_at(t) a ON a.id = w.person WHERE w.started AT TIME ZONE 'UTC' <= t$f$;

SELECT pg_temp.check('T3 nodes AT VALID TIME ' || t,
  format($q$SELECT (r->>'id')::bigint FROM creek.cypher('tg',
     $c$MATCH (p:Person) AT VALID TIME timestamp($t) RETURN p.id AS id$c$, '{"t": "%s"}') r$q$, t),
  format($q$SELECT id FROM pg_temp.person_at(timestamptz '%s+00')$q$, t))
FROM unnest(ARRAY['2024-01-05 00:00:00', '2024-02-20 12:00:00', '2024-08-01 00:00:00', '2025-06-01 00:00:00']) t;

SELECT pg_temp.check('T3 KNOWS AT VALID TIME ' || t,
  format($q$SELECT (r->>'src')::bigint, (r->>'dst')::bigint, (r->>'w')::int FROM creek.cypher('tg',
     $c$MATCH (a:Person)-[k:KNOWS]->(b:Person) AT VALID TIME timestamp($t) RETURN a.id AS src, b.id AS dst, k.w AS w$c$,
     '{"t": "%s"}') r$q$, t),
  format($q$SELECT src, dst, w FROM pg_temp.knows_at(timestamptz '%s+00')$q$, t))
FROM unnest(ARRAY['2024-02-12 01:00:00', '2024-03-01 00:00:00', '2024-06-01 00:00:00', '2024-09-15 06:30:00',
                  '2025-06-01 00:00:00']) t;
-- The same instant written with a zone offset, and the clause in front of MATCH.
SELECT pg_temp.check('T3 a time with a zone offset',
  $q$SELECT (r->>'n')::bigint FROM creek.cypher('tg',
     $c$AT VALID TIME timestamp($t) MATCH (a:Person)-[k:KNOWS]->(b:Person) RETURN count(*) AS n$c$,
     '{"t": "2024-06-01T02:00:00+02:00"}') r$q$,
  $q$SELECT count(*) FROM pg_temp.knows_at(timestamptz '2024-06-01 00:00:00+00')$q$);
-- A relationship ends exactly at its valid_to: not in the graph at that instant, in it just before.
SELECT pg_temp.check('T3 the end is exclusive',
  $q$SELECT x.at, (r->>'n')::bigint FROM (
       SELECT 'end' AS at, until AS t FROM tknows WHERE src = 5 AND until > since AND until < 'infinity'
       UNION ALL SELECT 'before', until - interval '1 microsecond' FROM tknows WHERE src = 5 AND until > since AND until < 'infinity') x,
     LATERAL creek.cypher('tg', $c$MATCH (a:Person {id: 5})-[k:KNOWS]->(b:Person) AT VALID TIME timestamp($t)
                                   RETURN count(*) AS n$c$,
                          jsonb_build_object('t', to_char(x.t AT TIME ZONE 'UTC', 'YYYY-MM-DD HH24:MI:SS.US'))) r$q$,
  $q$SELECT x.at, (SELECT count(*) FROM pg_temp.knows_at(x.t) WHERE src = 5) FROM (
       SELECT 'end' AS at, until AS t FROM tknows WHERE src = 5 AND until > since AND until < 'infinity'
       UNION ALL SELECT 'before', until - interval '1 microsecond' FROM tknows WHERE src = 5 AND until > since AND until < 'infinity') x$q$);
-- One pattern over every table: KNOWS and WORKS_AT by their periods, LIKES (no time) whenever both
-- persons are in the graph.
SELECT pg_temp.check('T3 a pattern over tables with and without time AT VALID TIME ' || t,
  format($q$SELECT r->>'l', r->>'a', r->>'b' FROM creek.cypher('tg',
     $c$MATCH (a)-[k]->(b) AT VALID TIME timestamp($t)
        RETURN label(k) AS l, a.id AS a, coalesce(b.cid, CAST(b.id AS STRING)) AS b$c$, '{"t": "%s"}') r$q$, t),
  format($q$SELECT 'KNOWS', src::text, dst::text FROM pg_temp.knows_at(timestamptz '%1$s+00')
     UNION ALL SELECT 'WORKS_AT', person::text, company FROM pg_temp.works_at(timestamptz '%1$s+00')
     UNION ALL SELECT 'LIKES', l.src::text, l.dst::text FROM tlikes l JOIN pg_temp.person_at(timestamptz '%1$s+00') a ON a.id = l.src
               JOIN pg_temp.person_at(timestamptz '%1$s+00') b ON b.id = l.dst$q$, t))
FROM unnest(ARRAY['2024-01-20 00:00:00', '2024-04-01 00:00:00', '2024-10-01 00:00:00']) t;
-- A list of times in one call.
SELECT pg_temp.check('T3 a list of times',
  $q$SELECT (r->>'t')::timestamp AT TIME ZONE 'UTC', (r->>'n')::bigint FROM creek.cypher('tg',
     $c$UNWIND [x IN $ts | timestamp(x)] AS t MATCH (a:Person)-[k:KNOWS]->(b:Person) AT VALID TIME t
        RETURN t, count(*) AS n$c$, '{"ts": ["2024-03-01 00:00:00", "2024-06-01 00:00:00", "2024-12-01 00:00:00"]}') r$q$,
  $q$SELECT t, (SELECT count(*) FROM pg_temp.knows_at(t))
     FROM unnest(ARRAY['2024-03-01 00:00:00+00', '2024-06-01 00:00:00+00', '2024-12-01 00:00:00+00']::timestamptz[]) t$q$);
SELECT pg_temp.check('T3 DURING',
  $q$SELECT (r->>'id')::bigint FROM creek.cypher('tg',
     $c$MATCH (p:Person) DURING VALID TIME PERIOD(timestamp($a), timestamp($b)) RETURN p.id AS id$c$,
     '{"a": "2024-01-05 00:00:00", "b": "2024-01-10 00:00:00"}') r$q$,
  $q$SELECT id FROM tperson WHERE joined < timestamptz '2024-01-10 00:00:00+00'
       AND (left_at IS NULL OR left_at > timestamptz '2024-01-05 00:00:00+00')$q$);
SELECT pg_temp.check('T3 THROUGHOUT',
  $q$SELECT (r->>'id')::bigint FROM creek.cypher('tg',
     $c$MATCH (p:Person) THROUGHOUT VALID TIME PERIOD(timestamp($a), timestamp($b)) RETURN p.id AS id$c$,
     '{"a": "2024-01-05 00:00:00", "b": "2024-08-10 00:00:00"}') r$q$,
  $q$SELECT id FROM tperson WHERE joined <= timestamptz '2024-01-05 00:00:00+00'
       AND (left_at IS NULL OR left_at >= timestamptz '2024-08-10 00:00:00+00')$q$);
-- SEQUENCED: one row per period; the count in each period is the SQL count at its start, the periods
-- tile the range, and neighbours differ.
CREATE TEMP TABLE seq AS
SELECT (regexp_match(r->>'_valid', '^\[(.*), (.*)\)$'))[1]::timestamp AT TIME ZONE 'UTC' AS s,
       (regexp_match(r->>'_valid', '^\[(.*), (.*)\)$'))[2]::timestamp AT TIME ZONE 'UTC' AS e, (r->>'n')::bigint AS n
FROM creek.cypher('tg', $c$SEQUENCED DURING PERIOD(timestamp('2024-02-01 00:00:00'), timestamp('2024-04-01 00:00:00'))
                           MATCH (a:Person)-[k:KNOWS]->(b:Person) RETURN count(*) AS n$c$) r;
SELECT pg_temp.ok(format('T3 SEQUENCED count is the SQL count in each of %s periods', count(*)),
         count(*) > 10 AND min(s) = timestamptz '2024-02-01 00:00:00+00' AND max(e) = timestamptz '2024-04-01 00:00:00+00'
         AND bool_and(n = (SELECT count(*) FROM pg_temp.knows_at(s)))
         AND bool_and(n = (SELECT count(*) FROM pg_temp.knows_at(e - interval '1 microsecond')))
         AND bool_and(next_s IS NULL OR (next_s = e AND next_n <> n)))
FROM (SELECT *, lead(s) OVER (ORDER BY s) AS next_s, lead(n) OVER (ORDER BY s) AS next_n FROM seq) x;
-- The period functions: the start as mapped; no end for NULL and 'infinity'; an end before the start
-- reads as the start (an empty period).
SELECT pg_temp.check('T3 VALID_FROM / VALID_TO',
  $q$SELECT (r->>'src')::bigint, (r->>'dst')::bigint, (r->>'vf')::timestamp AT TIME ZONE 'UTC',
            (r->>'vt')::timestamp AT TIME ZONE 'UTC' FROM creek.cypher('tg',
     $c$MATCH (a:Person)-[k:KNOWS]->(b:Person) RETURN a.id AS src, b.id AS dst, VALID_FROM(k) AS vf, VALID_TO(k) AS vt$c$) r$q$,
  $q$SELECT src, dst, since, CASE WHEN until = 'infinity' THEN NULL WHEN until < since THEN since ELSE until END FROM tknows$q$);

-- ---- T4: time-respecting paths equal brute force ----------------------------------------------
-- Every relationship happens at its valid_from; a path takes relationships at strictly increasing
-- times, the first one after the start time. Brute force: all (node, time) pairs reachable that way.
CREATE VIEW tedges AS
  SELECT 'P' || src AS s, 'P' || dst AS d, since AS ts FROM tknows
  UNION ALL SELECT 'P' || person, 'C' || company, started AT TIME ZONE 'UTC' FROM tworks;
-- arrival, hops: the earliest time and the fewest relationships (0 for the seed); moved: the earliest
-- arrival over at least one relationship (what a path pattern reports; a seed has one if a cycle returns).
CREATE FUNCTION pg_temp.earliest(seed text, t0 timestamptz, knows_only boolean)
RETURNS TABLE(node text, arrival timestamptz, hops int, moved timestamptz)
LANGUAGE sql AS $f$
  WITH RECURSIVE r(node, t, h) AS (
      SELECT seed, t0, 0
      UNION
      SELECT e.d, e.ts, r.h + 1 FROM r JOIN tedges e ON e.s = r.node AND e.ts > r.t
      WHERE NOT knows_only OR e.d LIKE 'P%')
  SELECT node, min(t), min(h), min(t) FILTER (WHERE h > 0) FROM r GROUP BY node $f$;

SELECT pg_temp.check('T4 T_REACH on the graph''s temporal projection, seed ' || v,
  format($q$SELECT coalesce('C' || (r->>'cid'), 'P' || (r->>'id')), (r->>'arrival')::timestamp AT TIME ZONE 'UTC'
     FROM creek.cypher('tg', $c$CALL T_REACH('tg', seeds := [{v: $v, t0: timestamp($t), label: 'Person'}])
                                RETURN node.id AS id, node.cid AS cid, arrival$c$, '{"v": %s, "t": "2024-01-01 00:00:00"}') r$q$, v),
  format($q$SELECT node, arrival FROM pg_temp.earliest('P%s', timestamptz '2024-01-01 00:00:00+00', false)$q$, v))
FROM unnest(ARRAY[1, 17, 42]) v;
SELECT pg_temp.check('T4 T_EARLIEST, several seeds in one call',
  $q$SELECT (r->>'q')::int, coalesce('C' || (r->>'cid'), 'P' || (r->>'id')), (r->>'arrival')::timestamp AT TIME ZONE 'UTC'
     FROM creek.cypher('tg', $c$CALL T_EARLIEST('tg', seeds := [{v: 3, t0: timestamp('2024-03-01 00:00:00'), label: 'Person'},
                                                               {v: 8, t0: timestamp('2024-06-01 00:00:00'), label: 'Person'}])
                                RETURN q, node.id AS id, node.cid AS cid, arrival$c$) r$q$,
  $q$SELECT 0, node, arrival FROM pg_temp.earliest('P3', timestamptz '2024-03-01 00:00:00+00', false)
     UNION ALL SELECT 1, node, arrival FROM pg_temp.earliest('P8', timestamptz '2024-06-01 00:00:00+00', false)$q$);
SELECT pg_temp.check('T4 T_REACH on one rel table',
  $q$SELECT 'P' || (r->>'id'), (r->>'arrival')::timestamp AT TIME ZONE 'UTC'
     FROM creek.cypher('tg', $c$CALL T_REACH('KNOWS', seeds := [{v: $v, t0: timestamp($t)}]) RETURN node.id AS id, arrival$c$,
                       '{"v": 1, "t": "2024-02-12 01:00:00"}') r$q$,
  $q$SELECT node, arrival FROM pg_temp.earliest('P1', timestamptz '2024-02-12 01:00:00+00', true)$q$);
SELECT pg_temp.check('T4 T_SHORTEST: fewest hops',
  $q$SELECT 'P' || (r->>'id'), (r->>'hops')::int
     FROM creek.cypher('tg', $c$CALL T_SHORTEST('KNOWS', seeds := [{v: 1, t0: timestamp('2024-01-01 00:00:00')}])
                                WHERE node.id <> 1 RETURN node.id AS id, hops$c$) r$q$,
  $q$SELECT node, hops FROM pg_temp.earliest('P1', timestamptz '2024-01-01 00:00:00+00', true) WHERE node <> 'P1'$q$);
SELECT pg_temp.check('T4 the TEMPORAL EARLIEST pattern',
  $q$SELECT 'P' || (r->>'id'), (r->>'arrival')::timestamp AT TIME ZONE 'UTC'
     FROM creek.cypher('tg', $c$MATCH (:Person {id: $v})-[e:KNOWS* TEMPORAL EARLIEST FROM timestamp($t)]->(b)
                                RETURN b.id AS id, ARRIVAL(e) AS arrival$c$, '{"v": 1, "t": "2024-01-01 00:00:00"}') r$q$,
  $q$SELECT node, moved FROM pg_temp.earliest('P1', timestamptz '2024-01-01 00:00:00+00', true) WHERE moved IS NOT NULL$q$);
-- T_DEGREE: the relationships of a node that began before a time.
SELECT pg_temp.check('T4 T_DEGREE',
  $q$SELECT (r->>'q')::int, (r->>'degree')::bigint
     FROM creek.cypher('tg', $c$CALL T_DEGREE('KNOWS', seeds := [{v: 1, t0: timestamp('2024-04-10 02:00:00')},
                                                                {v: 1, t0: timestamp('2025-01-01 00:00:00')},
                                                                {v: 30, t0: timestamp('2024-07-01 00:00:00')}])
                                RETURN q, degree$c$) r$q$,
  $q$SELECT q, (SELECT count(*) FROM tknows WHERE src = v AND since < t)
     FROM (VALUES (0, 1, timestamptz '2024-04-10 02:00:00+00'), (1, 1, timestamptz '2025-01-01 00:00:00+00'),
                  (2, 30, timestamptz '2024-07-01 00:00:00+00')) x(q, v, t)$q$);
-- T_EVOLUTION: the snapshot graph at each time (nodes and relationships by their periods).
SELECT pg_temp.check('T4 T_EVOLUTION: nodes and relationships of each snapshot',
  $q$SELECT (r->>'t')::timestamp AT TIME ZONE 'UTC', (r->>'nodes')::bigint, (r->>'edges')::bigint
     FROM creek.cypher('tg', $c$CALL T_EVOLUTION('tg', [x IN $ts | timestamp(x)]) RETURN t, nodes, edges$c$,
                       '{"ts": ["2024-01-15 00:00:00", "2024-03-01 00:00:00", "2024-09-01 00:00:00"]}') r$q$,
  $q$SELECT t, (SELECT count(*) FROM pg_temp.person_at(t)) + (SELECT count(*) FROM tcompany),
            (SELECT count(*) FROM pg_temp.knows_at(t)) + (SELECT count(*) FROM pg_temp.works_at(t))
     FROM unnest(ARRAY['2024-01-15 00:00:00+00', '2024-03-01 00:00:00+00', '2024-09-01 00:00:00+00']::timestamptz[]) t$q$);
-- TEMPORAL_DIFF: what is in the graph at the second time and not at the first (1), the reverse (-1).
SELECT pg_temp.check('T4 TEMPORAL_DIFF: relationships that began, ended and stayed',
  $q$SELECT (r->>'d')::int, (r->>'n')::bigint FROM creek.cypher('tg',
     $c$CALL TEMPORAL_DIFF(['Person'], ['KNOWS'], timestamp($a), timestamp($b)) WHERE kind = 'REL'
        RETURN _diff AS d, count(*) AS n$c$, '{"a": "2024-03-01 00:00:00", "b": "2024-09-01 00:00:00"}') r$q$,
  $q$SELECT d, count(*) FROM (
       SELECT (b.src IS NOT NULL)::int - (a.src IS NOT NULL)::int AS d
       FROM pg_temp.knows_at(timestamptz '2024-03-01 00:00:00+00') a
       FULL JOIN pg_temp.knows_at(timestamptz '2024-09-01 00:00:00+00') b ON a.src = b.src AND a.dst = b.dst) x
     GROUP BY d$q$);
-- Every other function a restricted connection may call runs on mapped tables.
SELECT pg_temp.runs('T4 ' || f, format($q$SELECT * FROM creek.cypher('tg', $c$CALL %s RETURN *$c$)$q$, call), atleast)
FROM (VALUES
  ('T_KHOP', $c$T_KHOP('KNOWS', seeds := [{v: 1, t0: timestamp('2024-01-01 00:00:00')}], k := 2)$c$, 2),
  ('T_REACH_WAIT', $c$T_REACH_WAIT('KNOWS', seeds := [{v: 1, t0: timestamp('2024-01-01 00:00:00'), delta: INTERVAL('60 days')}])$c$, 2),
  ('T_REACH_SERIES', $c$T_REACH_SERIES('KNOWS', v := 1, times := [timestamp('2024-03-01 00:00:00')], window := INTERVAL('90 days'))$c$, 1),
  ('T_FASTEST', $c$T_FASTEST('tg', seeds := [{v: 1, t0: timestamp('2024-01-01 00:00:00'), label: 'Person'}])$c$, 2),
  ('T_WSHORTEST', $c$T_WSHORTEST('KNOWS', seeds := [{v: 1, t0: timestamp('2024-01-01 00:00:00')}])$c$, 2),
  ('T_PATHS', $c$T_PATHS('KNOWS', seeds := [{v: 1, t0: timestamp('2024-01-01 00:00:00')}], max_hops := 3)$c$, 2),
  ('T_COUNT_PATHS', $c$T_COUNT_PATHS('KNOWS', seeds := [{v: 1, t0: timestamp('2024-01-01 00:00:00')}], k := 3)$c$, 2),
  ('T_NEW_PATHS', $c$T_NEW_PATHS('KNOWS', since := timestamp('2024-10-01 00:00:00'), max_hops := 2)$c$, 1),
  ('T_CYCLE', $c$T_CYCLE('KNOWS', seeds := [{v: 1, t0: timestamp('2024-01-01 00:00:00')}], k := 6)$c$, 0),
  ('T_TRIANGLES', $c$T_TRIANGLES('KNOWS', seeds := [{v: 1, t0: timestamp('2024-01-01 00:00:00'), delta: INTERVAL('300 days')}])$c$, 0),
  ('T_MOTIFS', $c$T_MOTIFS('KNOWS', INTERVAL('30 days'))$c$, 0),
  ('T_ASOF', $c$T_ASOF('KNOWS', seeds := [{v: 1, t0: timestamp('2024-06-01 00:00:00'), window: INTERVAL('300 days')}])$c$, 1),
  ('T_COMMON_NEIGHBORS', $c$T_COMMON_NEIGHBORS('KNOWS', seeds := [{v: 1, t0: timestamp('2024-12-01 00:00:00'), other: 2}])$c$, 1),
  ('T_PAGERANK', $c$T_PAGERANK('tg')$c$, 65),
  ('T_CLOSENESS', $c$T_CLOSENESS('tg', timestamp('2024-01-01 00:00:00'))$c$, 65),
  ('T_BETWEENNESS', $c$T_BETWEENNESS('KNOWS', timestamp('2024-01-01 00:00:00'), 2)$c$, 1),
  ('T_SNAPSHOT_WCC', $c$T_SNAPSHOT_WCC('tg', [timestamp('2024-06-01 00:00:00')])$c$, 60),
  ('T_SNAPSHOT_SCC', $c$T_SNAPSHOT_SCC('tg', [timestamp('2024-06-01 00:00:00')])$c$, 60),
  ('T_SNAPSHOT_KCORE', $c$T_SNAPSHOT_KCORE('tg', [timestamp('2024-06-01 00:00:00')])$c$, 60),
  ('T_SNAPSHOT_PAGERANK', $c$T_SNAPSHOT_PAGERANK('tg', [timestamp('2024-06-01 00:00:00')])$c$, 60),
  ('T_SNAPSHOT_LOUVAIN', $c$T_SNAPSHOT_LOUVAIN('tg', [timestamp('2024-06-01 00:00:00')])$c$, 60),
  ('T_COMMUNITY_EVOLUTION', $c$T_COMMUNITY_EVOLUTION('tg', [timestamp('2024-06-01 00:00:00'), timestamp('2024-09-01 00:00:00')])$c$, 1),
  ('TEMPORAL_DIFF', $c$TEMPORAL_DIFF(['Person'], ['KNOWS'], timestamp('2024-03-01 00:00:00'), timestamp('2024-09-01 00:00:00'))$c$, 60),
  ('T_GRAPH_STATS', $c$T_GRAPH_STATS('tg')$c$, 2),
  ('T_VALIDATE', $c$T_VALIDATE('tg')$c$, 2)) x(f, call, atleast);
SELECT pg_temp.runs('T4 TEMPORAL_REACHABLE',
  $q$SELECT * FROM creek.cypher('tg', $c$MATCH (a:Person {id: 1}), (b:Person)
       WHERE TEMPORAL_REACHABLE(a, b, timestamp('2024-01-01 00:00:00'), timestamp('2024-06-01 00:00:00')) RETURN b.id$c$)$q$, 2);
SELECT pg_temp.runs('T4 the TEMPORAL INTERVAL pattern',
  $q$SELECT * FROM creek.cypher('tg', $c$MATCH (:Person {id: 1})-[e:KNOWS* TEMPORAL INTERVAL FROM timestamp('2024-01-01 00:00:00')]->(b)
       RETURN b.id, ARRIVAL(e)$c$)$q$, 2);
SELECT pg_temp.expect_error('T4 an unknown seed is an error, not a crash',
  $q$SELECT * FROM creek.cypher('tg', $c$CALL T_REACH('KNOWS', seeds := [{v: 999, t0: timestamp('2024-01-01 00:00:00')}]) RETURN *$c$)$q$,
  'no Person with primary key 999');

-- ---- T5: what stays refused -------------------------------------------------------------------
SELECT pg_temp.expect_error('T5 ' || label, format($q$SELECT * FROM creek.cypher('tg', %L)$q$, stmt), pattern)
FROM (VALUES
  ('define a projection', $c$CALL PROJECT_TEMPORAL_GRAPH('mine', ['Person'], ['KNOWS'], '_valid_from')$c$, 'read-only.*PROJECT_TEMPORAL_GRAPH'),
  ('drop the projection', $c$CALL DROP_TEMPORAL_GRAPH('tg')$c$, 'read-only.*DROP_TEMPORAL_GRAPH'),
  ('create shortcuts', $c$CALL CREATE_TEMPORAL_SHORTCUTS('KNOWS')$c$, 'read-only.*CREATE_TEMPORAL_SHORTCUTS'),
  ('seeds from a file', $c$CALL T_REACH('tg', seeds := '/etc/passwd') RETURN *$c$, 'read-only.*not from a file'),
  ('seeds from a file, positional', $c$CALL T_EARLIEST('KNOWS', '/etc/passwd') RETURN *$c$, 'read-only.*not from a file'),
  ('a session default time', $c$CALL valid_time = '2024-01-01 00:00:00'$c$, 'read-only'),
  ('a write with a period', $c$CREATE (:Person {id: 999}) VALID FROM timestamp('2024-01-01 00:00:00')$c$, 'read-only'),
  ('an update of a period', $c$MATCH (p:Person {id: 1}) SET p.name = 'x' FOR PORTION OF VALID TIME FROM timestamp('2024-01-01 00:00:00') TO timestamp('2024-02-01 00:00:00')$c$, 'read-only'),
  ('change log', $c$CALL CHANGES('KNOWS', timestamp('2024-01-01 00:00:00'), timestamp('2025-01-01 00:00:00')) RETURN *$c$, 'read-only.*CHANGES'),
  ('transaction time', $c$MATCH (p:Person) AS OF SYSTEM TIME timestamp('2024-01-01 00:00:00') RETURN count(*)$c$, 'AS OF SYSTEM TIME'),
  ('sampling: T_WALK', $c$CALL T_WALK('KNOWS', seeds := [{v: 1, t0: timestamp('2024-01-01 00:00:00')}], length := 2) RETURN *$c$, 'read-only.*T_WALK'),
  ('sampling: T_SAMPLE_RECENT', $c$CALL T_SAMPLE_RECENT('KNOWS', seeds := [{v: 1, t0: timestamp('2024-06-01 00:00:00')}], fanouts := [2]) RETURN *$c$, 'read-only.*T_SAMPLE_RECENT'),
  ('diagnostics: T_KERNEL_TRAFFIC', $c$CALL T_KERNEL_TRAFFIC('KNOWS', seeds := [{v: 1, t0: timestamp('2024-01-01 00:00:00')}]) RETURN *$c$, 'read-only.*T_KERNEL_TRAFFIC'),
  ('a qualified name', $c$CALL TEMPORAL.T_REACH('KNOWS', seeds := [{v: 1, t0: timestamp('2024-01-01 00:00:00')}]) RETURN *$c$, 'read-only')
) x(label, stmt, pattern);
SELECT pg_temp.expect_error('T5 seeds from a file, as a parameter',
  $q$SELECT * FROM creek.cypher('tg', 'CALL T_REACH(''tg'', seeds := $s) RETURN *', '{"s": "/etc/passwd"}')$q$,
  'read-only.*not from a file');
SELECT pg_temp.check('T5 the projection is still there, and no other',
  $q$SELECT (r->>'n')::bigint FROM creek.cypher('tg',
     $c$CALL T_REACH('tg', seeds := [{v: 1, t0: timestamp('2024-01-01 00:00:00'), label: 'Person'}]) RETURN count(*) AS n$c$) r$q$,
  $q$SELECT count(*) FROM pg_temp.earliest('P1', timestamptz '2024-01-01 00:00:00+00', false)$q$);
SELECT pg_temp.expect_error('T5 no projection was defined',
  $q$SELECT * FROM creek.cypher('tg', $c$CALL T_REACH('mine', seeds := [{v: 1, t0: timestamp('2024-01-01 00:00:00')}]) RETURN *$c$)$q$,
  'temporal graph mine does not exist');

-- ---- T6: roles --------------------------------------------------------------------------------
CREATE ROLE treader LOGIN;
GRANT SELECT ON tperson, tcompany, tworks, tlikes TO treader;
GRANT SELECT (src, dst) ON tknows TO treader;       -- column privileges are not enough
CREATE TEMP TABLE expected AS
  SELECT (SELECT count(*) FROM pg_temp.knows_at(timestamptz '2024-06-01 00:00:00+00')) AS snapshot,
         (SELECT count(*) FROM pg_temp.earliest('P1', timestamptz '2024-01-01 00:00:00+00', false)) AS reach;
GRANT SELECT ON expected TO treader;
SET ROLE treader;
SELECT pg_temp.expect_error('T6 no SELECT on a mapped table: snapshot query',
  $q$SELECT * FROM creek.cypher('tg', $c$MATCH (p:Person) AT VALID TIME timestamp('2024-06-01 00:00:00') RETURN count(*)$c$)$q$,
  'permission denied for table tknows');
SELECT pg_temp.expect_error('T6 no SELECT on a mapped table: T_REACH',
  $q$SELECT * FROM creek.cypher('tg', $c$CALL T_REACH('tg', seeds := [{v: 1, t0: timestamp('2024-01-01 00:00:00'), label: 'Person'}]) RETURN *$c$)$q$,
  'permission denied for table tknows');
SELECT pg_temp.expect_error('T6 no SELECT on a mapped table: a snapshot algorithm',
  $q$SELECT * FROM creek.cypher('tg', $c$CALL T_SNAPSHOT_WCC('tg', [timestamp('2024-06-01 00:00:00')]) RETURN *$c$)$q$,
  'permission denied for table tknows');
RESET ROLE;
GRANT SELECT ON tknows TO treader;
SET ROLE treader;
SELECT pg_temp.check('T6 reader with SELECT: snapshot',
  $q$SELECT (r->>'n')::bigint FROM creek.cypher('tg',
     $c$MATCH (a:Person)-[k:KNOWS]->(b:Person) AT VALID TIME timestamp($t) RETURN count(*) AS n$c$, '{"t": "2024-06-01 00:00:00"}') r$q$,
  $q$SELECT snapshot FROM expected$q$);
SELECT pg_temp.check('T6 reader with SELECT: T_REACH',
  $q$SELECT (r->>'n')::bigint FROM creek.cypher('tg',
     $c$CALL T_REACH('tg', seeds := [{v: 1, t0: timestamp('2024-01-01 00:00:00'), label: 'Person'}]) RETURN count(*) AS n$c$) r$q$,
  $q$SELECT reach FROM expected$q$);
SELECT pg_temp.expect_error('T6 a reader cannot refresh', $q$SELECT creek.refresh('tg')$q$, 'permission denied to refresh graph "tg"');
SELECT pg_temp.expect_error('T6 a reader cannot map',
  $q$SELECT creek.add_rel_table('tg', 'K2', 'tknows', 'src', 'dst', 'Person', 'Person', 'since')$q$, 'permission denied to change graph tg');
SELECT pg_temp.expect_error('T6 a reader cannot drop the projection',
  $q$SELECT * FROM creek.cypher('tg', $c$CALL DROP_TEMPORAL_GRAPH('tg')$c$)$q$, 'read-only');
RESET ROLE;

-- ---- T8: graphs without valid time; plain queries on a graph with it ----------------------------
-- The same rows mapped without time (copies without 'infinity', which no mapping without time loads).
CREATE TABLE pperson AS SELECT id, name, joined, nullif(left_at, 'infinity') AS left_at FROM tperson;
CREATE TABLE pknows AS SELECT src, dst, since, nullif(until, 'infinity') AS until, w FROM tknows;
SELECT creek.create_graph('plain');
SELECT creek.add_node_table('plain', 'Person', 'pperson', 'id');
SELECT creek.add_rel_table('plain', 'KNOWS', 'pknows', 'src', 'dst', 'Person', 'Person');
SELECT creek.refresh('plain') AS plain \gset
SELECT pg_temp.ok('T8 refresh of a graph without valid time has no time entry',
  NOT (:'plain'::jsonb ? 'time') AND (:'plain'::jsonb -> 'rels' ->> 'KNOWS')::bigint = (SELECT count(*) FROM pknows));
SELECT pg_temp.check('T8 plain graph: rows and property types as before',
  $q$SELECT (r->>'src')::bigint, (r->>'dst')::bigint, (r->>'since')::timestamptz, (r->>'until')::timestamptz, (r->>'w')::int
     FROM creek.cypher('plain', $c$MATCH (a:Person)-[k:KNOWS]->(b:Person) RETURN a.id AS src, b.id AS dst, k.since AS since, k.until AS until, k.w AS w$c$) r$q$,
  $q$SELECT src, dst, since, until, w FROM pknows$q$);
SELECT pg_temp.check('T8 plain graph: time as an ordinary property',
  $q$SELECT (r->>'n')::bigint FROM creek.cypher('plain',
     $c$MATCH ()-[k:KNOWS]->() WHERE k.since >= timestamp($t) RETURN count(*) AS n$c$, '{"t": "2024-06-01 00:00:00"}') r$q$,
  $q$SELECT count(*) FROM pknows WHERE since >= timestamptz '2024-06-01 00:00:00+00'$q$);
SELECT pg_temp.check('T8 plain graph: a time clause filters nothing',
  $q$SELECT (r->>'n')::bigint FROM creek.cypher('plain',
     $c$MATCH ()-[k:KNOWS]->() AT VALID TIME timestamp('2024-06-01 00:00:00') RETURN count(*) AS n$c$) r$q$,
  $q$SELECT count(*) FROM pknows$q$);
SELECT pg_temp.expect_error('T8 plain graph: no temporal projection',
  $q$SELECT * FROM creek.cypher('plain', $c$CALL T_REACH('plain', seeds := [{v: 1, t0: 0}]) RETURN *$c$)$q$, 'temporal graph plain does not exist');
SELECT pg_temp.expect_error('T8 plain graph: no rel table with time',
  $q$SELECT * FROM creek.cypher('plain', $c$CALL T_REACH('KNOWS', seeds := [{v: 1, t0: 0}]) RETURN *$c$)$q$, 'temporal graph KNOWS does not exist');
SELECT pg_temp.ok('T8 plain graph: no temporal tables',
  (SELECT count(*) FROM creek.cypher('plain', 'CALL SHOW_TEMPORAL_TABLES() RETURN *')) = 0);
SELECT pg_temp.runs('T8 plain graph: algorithms', $q$SELECT * FROM creek.cypher('plain', $c$CALL page_rank('plain') RETURN node.id, rank$c$)$q$, 60);
-- On the graph with time, a query without a time clause is the query it was before: every row, the
-- mapped columns under their names and types ('infinity' reads NULL), algorithms over all relationships.
SELECT pg_temp.check('T8 graph with time: no time clause, every row; columns as before',
  $q$SELECT (r->>'src')::bigint, (r->>'dst')::bigint, (r->>'since')::timestamptz, (r->>'until')::timestamptz, (r->>'w')::int
     FROM creek.cypher('tg', $c$MATCH (a:Person)-[k:KNOWS]->(b:Person) RETURN a.id AS src, b.id AS dst, k.since AS since, k.until AS until, k.w AS w$c$) r$q$,
  $q$SELECT src, dst, since, until, w FROM pknows$q$);
SELECT pg_temp.check('T8 graph with time: the same text answers as on the plain graph',
  $q$SELECT r FROM creek.cypher('tg', $c$MATCH (a:Person)-[k:KNOWS]->(b:Person) WHERE k.since >= timestamp('2024-06-01 00:00:00')
                                        RETURN a.id, b.name, k.since, k.until ORDER BY a.id, b.id, k.since$c$) r$q$,
  $q$SELECT r FROM creek.cypher('plain', $c$MATCH (a:Person)-[k:KNOWS]->(b:Person) WHERE k.since >= timestamp('2024-06-01 00:00:00')
                                           RETURN a.id, b.name, k.since, k.until ORDER BY a.id, b.id, k.since$c$) r$q$);
SELECT pg_temp.check('T8 graph with time: algorithms on the plain projection, all nodes',
  $q$SELECT count(*) FROM creek.cypher('tg', $c$CALL page_rank('tg') RETURN node$c$)$q$,
  $q$SELECT (SELECT count(*) FROM tperson) + (SELECT count(*) FROM tcompany)$q$);
-- Node tables whose properties of one name differ in type (id bigint and id text) cannot share a
-- temporal projection: the graph is served, the refresh says why T_*('<graph>') is missing, and the
-- functions still run on one rel table.
CREATE TABLE tcompany2 AS SELECT cid AS id, title FROM tcompany;
ALTER TABLE tcompany2 ADD PRIMARY KEY (id);
SELECT creek.create_graph('th');
SELECT creek.add_node_table('th', 'Person', 'tperson', 'id', 'joined', 'left_at');
SELECT creek.add_node_table('th', 'Company', 'tcompany2', 'id');
SELECT creek.add_rel_table('th', 'KNOWS', 'tknows', 'src', 'dst', 'Person', 'Person', 'since', 'until');
SELECT creek.add_rel_table('th', 'WORKS_AT', 'tworks', 'person', 'company', 'Person', 'Company', 'started');
SELECT creek.refresh('th') AS th \gset
SELECT pg_temp.ok('T8 refresh reports why there is no temporal projection: ' || (:'th'::jsonb -> 'time' ->> 'temporal_graph_error'),
  :'th'::jsonb -> 'time' -> 'temporal_graph' = 'null'::jsonb
  AND :'th'::jsonb -> 'time' ->> 'temporal_graph_error' ~ 'different types');
SELECT pg_temp.check('T8 without the projection: snapshots',
  $q$SELECT (r->>'n')::bigint FROM creek.cypher('th',
     $c$MATCH (a:Person)-[k:KNOWS]->(b:Person) AT VALID TIME timestamp('2024-06-01 00:00:00') RETURN count(*) AS n$c$) r$q$,
  $q$SELECT count(*) FROM pg_temp.knows_at(timestamptz '2024-06-01 00:00:00+00')$q$);
SELECT pg_temp.check('T8 without the projection: T_REACH on one rel table',
  $q$SELECT 'P' || (r->>'id'), (r->>'arrival')::timestamp AT TIME ZONE 'UTC'
     FROM creek.cypher('th', $c$CALL T_REACH('KNOWS', seeds := [{v: 1, t0: timestamp('2024-01-01 00:00:00')}]) RETURN node.id AS id, arrival$c$) r$q$,
  $q$SELECT node, arrival FROM pg_temp.earliest('P1', timestamptz '2024-01-01 00:00:00+00', true)$q$);
-- Dates and integers as time, each in its own graph.
CREATE TABLE dnode(id bigint PRIMARY KEY);
INSERT INTO dnode SELECT generate_series(1, 20);
CREATE TABLE dedge(src bigint, dst bigint, day date, last_day date, step int);
INSERT INTO dedge SELECT i, (i * 7) % 20 + 1, date '2024-01-01' + (i * 5) % 60,
                         CASE WHEN i % 3 = 0 THEN 'infinity'::date WHEN i % 3 = 1 THEN date '2024-01-01' + (i * 5) % 60 + 10 END, (i * 3) % 17
FROM generate_series(1, 20) i;
SELECT creek.create_graph('dg');
SELECT creek.add_node_table('dg', 'N', 'dnode', 'id');
SELECT creek.add_rel_table('dg', 'E', 'dedge', 'src', 'dst', 'N', 'N', valid_from => 'day', valid_to => 'last_day');
SELECT creek.create_graph('ig');
SELECT creek.add_node_table('ig', 'N', 'dnode', 'id');
CREATE TABLE iedge AS SELECT src, dst, step FROM dedge;   -- 'infinity' in a column that is not valid_to fails a refresh, as before
SELECT creek.add_rel_table('ig', 'E', 'iedge', 'src', 'dst', 'N', 'N', valid_from => 'step');
SELECT (creek.refresh('dg') -> 'time' ->> 'kind') || ' ' || (creek.refresh('ig') -> 'time' ->> 'kind') AS kinds \gset
\echo kinds of time: :kinds
SELECT pg_temp.check('T8 dates as time: snapshot at ' || d,
  format($q$SELECT (r->>'src')::bigint, (r->>'dst')::bigint FROM creek.cypher('dg',
     $c$MATCH (a:N)-[e:E]->(b:N) AT VALID TIME date($d) RETURN a.id AS src, b.id AS dst$c$, '{"d": "%s"}') r$q$, d),
  format($q$SELECT src, dst FROM dedge WHERE day <= date '%1$s' AND (last_day IS NULL OR date '%1$s' < last_day)$q$, d))
FROM unnest(ARRAY['2024-01-20', '2024-02-15', '2024-06-01']) d;
SELECT pg_temp.check('T8 integers as time: snapshot and a list of seeds as a parameter',
  $q$SELECT 's', (r->>'src')::bigint, (r->>'dst')::bigint FROM creek.cypher('ig',
       $c$MATCH (a:N)-[e:E]->(b:N) AT VALID TIME $t RETURN a.id AS src, b.id AS dst$c$, '{"t": 8}') r
     UNION ALL SELECT 'q' || (r->>'q'), (r->>'id')::bigint, (r->>'arrival')::bigint FROM creek.cypher('ig',
       $c$CALL T_REACH('ig', seeds := $seeds) RETURN q, node.id AS id, arrival$c$, '{"seeds": [{"v": 1, "t0": 0}, {"v": 2, "t0": 5}]}') r$q$,
  $q$SELECT 's', src, dst FROM iedge WHERE step <= 8
     UNION ALL SELECT 'q' || q, node, min(t) FROM (
       WITH RECURSIVE r(q, node, t) AS (VALUES (0, 1::bigint, 0), (1, 2::bigint, 5)
         UNION SELECT r.q, e.dst, e.step FROM r JOIN iedge e ON e.src = r.node AND e.step > r.t)
       SELECT * FROM r) x GROUP BY q, node$q$);
\echo SQL CHECKS PASSED
SQL
STATUS=$?
grep -v '^$' "$WORK/test.out"
[ "$STATUS" = 0 ] || fail "SQL script (exit $STATUS)"
grep -q "SQL CHECKS PASSED" "$WORK/test.out" || fail "did not reach the end of the SQL checks"
grep -q "FAILED" "$WORK/test.out" && fail "a check failed"

# ---- T7: batches -------------------------------------------------------------------------------
# A session locks thold (SHARE UPDATE EXCLUSIVE, as refresh takes it), a refresh of graph `hold` makes
# the worker wait for that lock; when 8 creek.cypher calls are queued the lock is released: the worker
# finishes the refresh and takes the queued calls together.
"${ADMIN[@]}" >"$WORK/hold.out" 2>&1 <<'SQL' || { cat "$WORK/hold.out"; fail "T7 setup"; }
CREATE TABLE thold(id bigint PRIMARY KEY);
INSERT INTO thold VALUES (1);
SELECT creek.create_graph('hold');
SELECT creek.add_node_table('hold', 'H', 'thold', 'id');
CREATE FUNCTION knows_count_at(t timestamptz) RETURNS bigint LANGUAGE sql AS $f$
  SELECT count(*) FROM tknows k JOIN tperson a ON a.id = k.src JOIN tperson b ON b.id = k.dst
  WHERE k.since <= t AND (k.until IS NULL OR t < k.until) AND a.joined <= t AND (a.left_at IS NULL OR t < a.left_at)
    AND b.joined <= t AND (b.left_at IS NULL OR t < b.left_at) $f$;
SQL
batches() {
    "${ADMIN[@]}" -At -c "SELECT (creek.worker_status()->>'batches')::bigint" || fail "worker_status"
}
hold() {
    rm -f "$WORK/hold.fifo"
    mkfifo "$WORK/hold.fifo"
    "${PSQL[@]}" -U creek_admin -At <"$WORK/hold.fifo" >"$WORK/holder_$1.out" 2>&1 &
    HOLDER=$!
    exec 4>"$WORK/hold.fifo"
    echo "BEGIN; LOCK TABLE thold IN SHARE UPDATE EXCLUSIVE MODE; SELECT 'locked';" >&4
    for _ in $(seq 1 100); do grep -q '^locked' "$WORK/holder_$1.out" && break; sleep 0.05; done
    "${ADMIN[@]}" -At -c "SELECT creek.refresh('hold')->>'total_ms'" >"$WORK/hold_$1.out" 2>&1 4>&- &
    REFRESH=$!
    for _ in $(seq 1 200); do
        [ "$("${ADMIN[@]}" -At -c "SELECT count(*) FROM pg_locks WHERE NOT granted AND relation = 'thold'::regclass")" -ge 1 ] && break
        sleep 0.05
    done
}
release() {   # release <n> (background children must not hold fd 4: the holder would never see EOF)
    for _ in $(seq 1 200); do
        [ "$("${ADMIN[@]}" -At -c "SELECT count(*) FROM pg_stat_activity WHERE state = 'active' AND query LIKE '%creek.cypher(''tg%' AND pid <> pg_backend_pid()")" -ge "$1" ] && break
        sleep 0.05
    done
    echo "COMMIT;" >&4
    exec 4>&-
    wait "$HOLDER" "$REFRESH"
}
B0=$(batches)
hold snap
for c in $(seq 1 8); do
    "${PSQL[@]}" -U creek_admin -At -c "SELECT 'n=' || (r->>'n') FROM creek.cypher('tg', 'MATCH (a:Person)-[k:KNOWS]->(b:Person) AT VALID TIME timestamp(\$t) RETURN count(*) AS n', '{\"t\": \"2024-0$c-15 00:00:00\"}') r" \
        >"$WORK/snap_$c.out" 2>&1 4>&- &
done
release 8
wait
B1=$(batches)
for c in $(seq 1 8); do
    want=$("${ADMIN[@]}" -At -c "SELECT knows_count_at(timestamptz '2024-0$c-15 00:00:00+00')") || fail "T7 SQL side"
    grep -q "^n=$want\$" "$WORK/snap_$c.out" || { cat "$WORK/snap_$c.out"; fail "T7: session $c (2024-0$c-15) expected n=$want"; }
done
[ "$B1" -gt "$B0" ] || fail "T7: the held snapshot queries did not form a batch"
echo "PASS T7 one batch of snapshot queries at 8 different times, each equal to SQL (batches $B0 -> $B1)"
hold reach
for c in $(seq 1 8); do
    "${PSQL[@]}" -U creek_admin -At -c "SELECT 'n=' || (r->>'n') || ' last=' || (r->>'last') FROM creek.cypher('tg', 'CALL T_REACH(''KNOWS'', seeds := [{v: \$v, t0: timestamp(\$t)}]) RETURN count(*) AS n, max(arrival) AS last', '{\"v\": $((c * 7)), \"t\": \"2024-0$c-01 00:00:00\"}') r" \
        >"$WORK/reach_$c.out" 2>&1 4>&- &
done
release 8
wait
B2=$(batches)
for c in $(seq 1 8); do
    want=$("${ADMIN[@]}" -At -c "WITH RECURSIVE r(node, t) AS (
          SELECT $((c * 7))::bigint, timestamptz '2024-0$c-01 00:00:00+00'
          UNION SELECT e.dst, e.since FROM r JOIN tknows e ON e.src = r.node AND e.since > r.t)
        SELECT 'n=' || count(DISTINCT node) || ' last=' || to_char(max(m) AT TIME ZONE 'UTC', 'YYYY-MM-DD HH24:MI:SS')
        FROM (SELECT node, min(t) AS m FROM r GROUP BY node) x") || fail "T7 SQL side"
    grep -q "^$want\$" "$WORK/reach_$c.out" || { cat "$WORK/reach_$c.out"; fail "T7: T_REACH session $c expected '$want'"; }
done
[ "$B2" -gt "$B1" ] || fail "T7: the held T_REACH calls did not form a batch"
echo "PASS T7 one batch of T_REACH calls with 8 different seeds, each equal to brute force (batches $B1 -> $B2)"
echo "creek_pg temporal: PASS"
