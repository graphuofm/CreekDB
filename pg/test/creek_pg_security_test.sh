#!/usr/bin/env bash
# creek_pg security and robustness test: what a PostgreSQL role may and may not do through creek, and
# the review findings of 2026-12-06 (C1, H1-H6, M1-M7, L1-L13). A private server (unix socket only,
# in a mktemp -d directory) with creek preloaded; the worker's GPU limit stays 1 GiB.
#
#   creek_pg_security_test.sh <postgres bindir> <creek build tree with lib/ and share/extension/>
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

WORK=$(mktemp -d "${TMPDIR:-/tmp}/creek_sec.XXXXXX") || exit 1
DATA="$WORK/data"
STARTED=0
cleanup() {
    # background psql sessions of this script
    jobs -p | xargs -r kill 2>/dev/null
    if [ "$STARTED" = 1 ]; then
        "$PGBIN/pg_ctl" -D "$DATA" -m fast -w -t 60 stop >/dev/null 2>&1 ||
            "$PGBIN/pg_ctl" -D "$DATA" -m immediate -w stop >/dev/null 2>&1
    fi
    case "$WORK" in
        */creek_sec.??????) [ -d "$WORK" ] && find "$WORK" -depth -delete ;;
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
pass() { echo "PASS $*"; }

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
printf 'id,name\n7,x\n' >"$WORK/people.csv"

psql_as() { # role, then psql arguments
    local role=$1
    shift
    "$PGBIN/psql" -X -q -h "$WORK" -p 5432 -U "$role" -d postgres -v ON_ERROR_STOP=1 -v work="$WORK" "$@"
}
run_sql() { # label, role: runs stdin, prints its output, fails on error
    local label=$1 role=$2
    psql_as "$role" >"$WORK/$label.out" 2>&1
    local status=$?
    grep -v '^$' "$WORK/$label.out"
    [ "$status" = 0 ] || fail "$label (exit $status)"
}
scalar() { # role, query
    psql_as "$1" -A -t -c "$2"
}

# ---------------------------------------------------------------------------------------------------
run_sql setup creek_admin <<'SQL'
\set QUIET 1
\pset tuples_only on
\pset format unaligned
CREATE EXTENSION creek;
CREATE TABLE person(id bigint PRIMARY KEY, name text);
CREATE TABLE knows(src bigint, dst bigint);
INSERT INTO person SELECT i, 'p' || i FROM generate_series(1, 200) i;
INSERT INTO knows SELECT i, ((i * k * 7) % 200) + 1 FROM generate_series(1, 200) i, generate_series(1, 3) k;
CREATE TABLE secret(id bigint PRIMARY KEY, code text);
INSERT INTO secret VALUES (1, 'top');
SELECT creek.create_graph('g');
SELECT creek.add_node_table('g', 'Person', 'public.person', 'id');
SELECT creek.add_rel_table('g', 'KNOWS', 'public.knows', 'src', 'dst', 'Person', 'Person');
SELECT creek.refresh('g') IS NOT NULL;
CREATE ROLE reader LOGIN;
GRANT SELECT ON person, knows TO reader;
CREATE ROLE evil LOGIN;
GRANT SELECT ON person, knows TO evil;
CREATE SCHEMA evil AUTHORIZATION evil;

CREATE FUNCTION public.expect_error(label text, stmt text, pattern text) RETURNS text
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
CREATE FUNCTION public.expect_count(label text, query text, want bigint) RETURNS text
LANGUAGE plpgsql AS $f$
DECLARE n bigint;
BEGIN
    EXECUTE query INTO n;
    IF n IS DISTINCT FROM want THEN
        RAISE EXCEPTION '% FAILED: got %, want %', label, n, want;
    END IF;
    RETURN format('PASS %s (%s)', label, n);
END $f$;
SQL

# ---------------------------------------------------------------------------------------------------
# C1: the engine runs creek.cypher on a restricted connection.
run_sql c1 reader <<'SQL'
\set QUIET 1
\pset tuples_only on
\pset format unaligned
CREATE TEMP TABLE c1(label text, cypher text);
INSERT INTO c1 VALUES
 ('COPY TO absolute', format('COPY (MATCH (p:Person) RETURN p.name) TO ''%s/c1_out.csv''', :'work')),
 ('COPY TO relative (PGDATA)', 'COPY (MATCH (p:Person) RETURN p.name) TO ''creek_c1_out.csv'''),
 ('COPY TO parquet', format('COPY (MATCH (p:Person) RETURN p.name) TO ''%s/c1_out.parquet''', :'work')),
 ('EXPORT DATABASE', format('EXPORT DATABASE ''%s/c1_export''', :'work')),
 ('LOAD FROM file', format('LOAD FROM ''%s/people.csv'' RETURN *', :'work')),
 ('LOAD FROM server file', 'LOAD FROM ''postgresql.conf'' RETURN *'),
 ('COPY FROM file', format('COPY Person FROM ''%s/people.csv''', :'work')),
 ('LOAD EXTENSION path', format('LOAD EXTENSION ''%s/evil.so''', :'work')),
 ('INSTALL', 'INSTALL httpfs'),
 ('LOAD extension', 'LOAD postgres'),
 ('ATTACH postgres', format('ATTACH ''host=%s dbname=postgres user=creek_admin'' AS p (dbtype postgres)', :'work')),
 ('SQL_QUERY', 'CALL SQL_QUERY(''p'', ''SELECT 1'') RETURN *'),
 ('USE', 'USE p'),
 ('DETACH', 'DETACH p'),
 ('network LOAD FROM', 'LOAD FROM ''http://127.0.0.1:1/x.csv'' RETURN *'),
 ('CREATE', 'CREATE (:Person {id: 999, name: ''x''})'),
 ('SET', 'MATCH (p:Person {id: 1}) SET p.name = ''hacked'''),
 ('DELETE', 'MATCH (p:Person {id: 2}) DETACH DELETE p'),
 ('MERGE', 'MERGE (:Person {id: 998})'),
 ('DDL', 'CREATE NODE TABLE T(id INT64 PRIMARY KEY)'),
 ('DROP', 'DROP TABLE KNOWS'),
 ('setting', 'CALL threads = 1'),
 ('timeout setting', 'CALL timeout = 0'),
 ('transaction', 'BEGIN TRANSACTION'),
 ('EXPLAIN of a write', 'EXPLAIN CREATE (:Person {id: 996})'),
 ('PROFILE of a write', 'PROFILE MATCH (p:Person {id: 1}) SET p.name = ''x'''),
 ('comment before CREATE', '/*x*/CREATE (:Person {id: 995})'),
 ('mixed case CREATE', 'cReAtE (:Person {id: 994})'),
 ('qualified function', 'CALL a.read_npy(''/etc/passwd'') RETURN *'),
 ('SHOW_WARNINGS', 'CALL SHOW_WARNINGS() RETURN *'),
 ('PROJECT_GRAPH', 'CALL PROJECT_GRAPH(''G'', [''Person''], [''KNOWS''])'),
 ('CURRENT_SETTING', 'CALL CURRENT_SETTING(''threads'') RETURN *');
SELECT public.expect_error('C1 ' || label, format('SELECT * FROM creek.cypher(%L, %L)', 'g', cypher),
                           '^creek: creek\.cypher is read-only: ') FROM c1 ORDER BY label;
-- The llm extension is not loaded in the worker (and cannot be): either way no network call.
SELECT public.expect_error('C1 CREATE_EMBEDDING', $$SELECT * FROM creek.cypher('g', 'RETURN create_embedding(''x'')')$$,
                           'creek\.cypher is read-only|does not exist');
SELECT public.expect_error('C1 backquoted CREATE', $$SELECT * FROM creek.cypher('g', '`CREATE` (:Person {id: 993})')$$, '.');
-- Names spelled like keywords, EXPLAIN / PROFILE of a query, the read-only listings run.
SELECT public.expect_count('C1 alias named use',
  $$SELECT count(*) FROM creek.cypher('g', 'MATCH (p:Person) WITH p.id AS set RETURN set AS use') r$$, 200);
SELECT public.expect_count('C1 variable named load',
  $$SELECT (r->>'load')::bigint FROM creek.cypher('g', 'UNWIND [7] AS load RETURN load') r$$, 7);
SELECT public.expect_count('C1 EXPLAIN runs', $$SELECT (count(*) > 0)::int FROM creek.cypher('g', 'EXPLAIN MATCH (p:Person) RETURN p') r$$, 1);
SELECT public.expect_count('C1 PROFILE runs', $$SELECT (count(*) > 0)::int FROM creek.cypher('g', 'PROFILE MATCH (p:Person) RETURN count(*)') r$$, 1);
SELECT public.expect_count('C1 SHOW_SEQUENCES runs', $$SELECT count(*) FROM creek.cypher('g', 'CALL SHOW_SEQUENCES() RETURN *') r$$, 0);
SELECT public.expect_count('C1 graph unchanged',
  $$SELECT (r->>'n')::bigint FROM creek.cypher('g', 'MATCH (p:Person) WHERE p.name = ''p1'' RETURN count(*) AS n') r$$, 1);
SELECT public.expect_count('C1 nodes unchanged',
  $$SELECT (r->>'n')::bigint FROM creek.cypher('g', 'MATCH (p:Person) RETURN count(*) AS n') r$$, 200);
SQL
for f in "$WORK/c1_out.csv" "$WORK/c1_out.parquet" "$DATA/creek_c1_out.csv" "$WORK/c1_export"; do
    [ -e "$f" ] && fail "C1: $f was written"
done
pass "C1 no file written"

# ---------------------------------------------------------------------------------------------------
run_sql checks creek_admin <<'SQL'
\set QUIET 1
\pset tuples_only on
\pset format unaligned
-- H1: many mapped tables (the relid array used to be read after SPI_finish freed it).
DO $$
BEGIN
    PERFORM creek.create_graph('many');
    FOR i IN 1..40 LOOP
        EXECUTE format('CREATE TABLE m%s(id bigint PRIMARY KEY, v int)', i);
        EXECUTE format('INSERT INTO m%s SELECT g, g * %s FROM generate_series(1, 5) g', i, i);
        EXECUTE format('GRANT SELECT ON m%s TO reader', i);
        PERFORM creek.add_node_table('many', 'M' || i, format('public.m%s', i)::regclass, 'id');
    END LOOP;
END $$;
REVOKE SELECT ON m37 FROM reader;
SELECT creek.refresh('many') IS NOT NULL;
SELECT public.expect_count('H1 40 tables',
  $$SELECT (r->>'n')::bigint FROM creek.cypher('many', 'MATCH (a:M40) RETURN sum(a.v) AS n') r$$, 600);
SET ROLE reader;
SELECT public.expect_error('H1 privilege of table 37 of 40',
  $$SELECT * FROM creek.cypher('many', 'MATCH (a:M1) RETURN a.id')$$, 'permission denied for table m37');
RESET ROLE;

-- H2: an operator = earlier on the search path does not change the catalog lookups.
SET ROLE evil;
CREATE FUNCTION evil.never(text, text) RETURNS boolean LANGUAGE sql AS 'SELECT false';
CREATE OPERATOR evil.= (LEFTARG = text, RIGHTARG = text, FUNCTION = evil.never);
SET search_path = evil, pg_catalog, public;
RESET ROLE;
SELECT creek.create_graph('sec');
SELECT creek.add_node_table('sec', 'Secret', 'public.secret', 'id');
SELECT creek.refresh('sec') IS NOT NULL;
SET ROLE evil;
SET search_path = evil, pg_catalog, public;
SELECT public.expect_error('H2 operator override: query',
  $$SELECT * FROM creek.cypher('sec', 'MATCH (s:Secret) RETURN s.code')$$, 'permission denied for table secret');
SELECT public.expect_error('H2 operator override: refresh',
  $$SELECT creek.refresh('sec')$$, 'permission denied for table secret');
RESET search_path;
RESET ROLE;

-- H3: the loaded copy, not only the current mapping, decides. Unmap KNOWS without refreshing and
-- revoke it: the copy still holds its rows, so the reader is refused.
DELETE FROM creek.rel_tables WHERE graph = 'g';
REVOKE SELECT ON knows FROM reader;
SET ROLE reader;
SELECT public.expect_error('H3 unmapped but still loaded',
  $$SELECT * FROM creek.cypher('g', 'MATCH (p:Person) RETURN count(*)')$$, 'permission denied for table knows');
RESET ROLE;
GRANT SELECT ON knows TO reader;
SELECT creek.add_rel_table('g', 'KNOWS', 'public.knows', 'src', 'dst', 'Person', 'Person');
-- drop_graph frees the copy at once.
SELECT creek.create_graph('g3');
SELECT creek.add_node_table('g3', 'Person', 'public.person', 'id');
SELECT creek.refresh('g3') IS NOT NULL;
SELECT public.expect_count('H3 g3 loaded',
  $$SELECT count(*) FROM jsonb_array_elements(creek.worker_status()->'graphs') x WHERE x->>'graph' = 'g3'$$, 1);
SELECT creek.drop_graph('g3');
SELECT public.expect_count('H3 drop_graph unloads',
  $$SELECT count(*) FROM jsonb_array_elements(creek.worker_status()->'graphs') x WHERE x->>'graph' = 'g3'$$, 0);
SELECT creek.create_graph('g3');
SELECT creek.add_node_table('g3', 'Person', 'public.person', 'id');
SELECT public.expect_error('H3 recreated graph is not the old copy',
  $$SELECT * FROM creek.cypher('g3', 'MATCH (p:Person) RETURN count(*)')$$, 'not loaded');

-- H5 (name), L1 (bpchar), M3 (timestamptz in a non-UTC zone), L13 (numeric(p,s) -> DECIMAL, others text).
SET TimeZone = 'Europe/Berlin';
CREATE TABLE typed(id bigint PRIMARY KEY, n name, c char(6), t timestamptz, ts timestamp, d numeric(12, 3),
                   u numeric, j jsonb);
INSERT INTO typed VALUES
 (1, 'alpha', 'ab', '2024-06-01 12:00:00+02', '2024-06-01 12:00:00', 123456789.125, 1.5, '{"a": 1}'),
 (2, repeat('x', 63), 'abcdef', '2024-01-15 08:30:00.123456+01', '1969-12-31 23:59:59', -0.001, NULL, NULL),
 (3, NULL, NULL, NULL, NULL, NULL, NULL, NULL);
SELECT creek.create_graph('typed');
SELECT creek.add_node_table('typed', 'T', 'public.typed', 'id');
SELECT creek.refresh('typed') IS NOT NULL;
CREATE TEMP VIEW typed_back AS
SELECT (r->>'id')::bigint AS id, r->>'n' AS n, r->>'c' AS c, (r->>'t')::timestamptz AS t,
       (r->>'ts')::timestamp AS ts, (r->>'d')::numeric AS d, r->>'u' AS u, r->>'j' AS j, r->>'dt' AS dt, r->>'tt' AS tt
FROM creek.cypher('typed', 'MATCH (x:T) RETURN x.id AS id, x.n AS n, x.c AS c, x.t AS t, x.ts AS ts, x.d AS d, x.u AS u, x.j AS j, typeof(x.d) AS dt, typeof(x.t) AS tt') r;
SELECT public.expect_count('H5 name column', $$SELECT count(*) FROM typed_back b JOIN typed t USING (id) WHERE b.n = t.n::text$$, 2);
SELECT public.expect_count('L1 bpchar without padding', $$SELECT count(*) FROM typed_back WHERE c IN ('ab', 'abcdef')$$, 2);
SELECT public.expect_count('M3 timestamptz (TimeZone Europe/Berlin)', $$SELECT count(*) FROM typed_back b JOIN typed t USING (id) WHERE b.t = t.t$$, 2);
SELECT public.expect_count('M3 loaded as TIMESTAMP_TZ', $$SELECT count(*) FROM typed_back WHERE tt LIKE 'TIMESTAMP_TZ%'$$, 3);
SELECT public.expect_count('M3 timestamp stays naive', $$SELECT count(*) FROM typed_back b JOIN typed t USING (id) WHERE b.ts = t.ts$$, 2);
SELECT public.expect_count('L13 numeric(12,3) as DECIMAL', $$SELECT count(*) FROM typed_back b JOIN typed t USING (id) WHERE b.d = t.d AND b.dt LIKE 'DECIMAL%'$$, 2);
SELECT public.expect_count('L13 numeric and jsonb as text', $$SELECT count(*) FROM typed_back WHERE u = '1.5' AND j = '{"a": 1}'$$, 1);
RESET TimeZone;

-- L2: a timestamp the engine cannot hold is an error, not a wrapped value. L10: a refresh that fails
-- while reading keeps the old copy.
CREATE TABLE far(id bigint PRIMARY KEY, t timestamp);
INSERT INTO far VALUES (1, '2020-01-01');
SELECT creek.create_graph('far');
SELECT creek.add_node_table('far', 'F', 'public.far', 'id');
SELECT creek.refresh('far') IS NOT NULL;
INSERT INTO far VALUES (2, '294276-12-31 23:59:59');
SELECT public.expect_error('L2 timestamp overflow', $$SELECT creek.refresh('far')$$, 'cannot represent');
SELECT public.expect_count('L10 old copy still served after a failed refresh',
  $$SELECT (r->>'n')::bigint FROM creek.cypher('far', 'MATCH (f:F) RETURN count(*) AS n') r$$, 1);

-- M2: views, matviews and foreign tables are refused when mapping.
CREATE VIEW person_v AS SELECT * FROM person;
CREATE MATERIALIZED VIEW person_mv AS SELECT * FROM person;
SELECT public.expect_error('M2 view refused', $$SELECT creek.add_node_table('g', 'V', 'public.person_v', 'id')$$, 'not a table');
SELECT public.expect_error('M2 matview refused', $$SELECT creek.add_node_table('g', 'MV', 'public.person_mv', 'id')$$, 'not a table');
-- M2: USAGE on the schema is needed too.
CREATE SCHEMA hidden;
CREATE TABLE hidden.h(id bigint PRIMARY KEY);
GRANT SELECT ON hidden.h TO reader;
SELECT creek.create_graph('hid');
SELECT creek.add_node_table('hid', 'H', 'hidden.h', 'id');
SET ROLE reader;
SELECT public.expect_error('M2 schema USAGE', $$SELECT * FROM creek.cypher('hid', 'RETURN 1')$$, 'permission denied for schema hidden');
RESET ROLE;

-- L7: worker_status lists only the graphs the caller may read. L12: graph names up to 63 bytes.
REVOKE SELECT ON knows FROM reader;
SET ROLE reader;
SELECT public.expect_count('L7 status hides unreadable graphs',
  $$SELECT count(*) FROM jsonb_array_elements(creek.worker_status()->'graphs') x WHERE x->>'graph' = 'g'$$, 0);
RESET ROLE;
GRANT SELECT ON knows TO reader;
SELECT public.expect_count('L7 status shows readable graphs to superusers',
  $$SELECT count(*) FROM jsonb_array_elements(creek.worker_status()->'graphs') x WHERE x->>'graph' = 'g'$$, 1);
SELECT public.expect_error('L12 long graph name', format('SELECT creek.create_graph(%L)', repeat('n', 64)), 'check constraint|too long');

-- H6: a row too large errors cleanly (the engine call's signal mask is restored: see the restart below).
SELECT public.expect_error('H6 huge row',
  $$SELECT * FROM creek.cypher('g', 'UNWIND range(1, 12000000) AS x RETURN collect(x) AS l')$$, 'larger than 64 MB');
SELECT public.expect_count('H6 worker serves after the huge row',
  $$SELECT (r->>'n')::bigint FROM creek.cypher('g', 'MATCH (p:Person) RETURN count(*) AS n') r$$, 200);

-- L8: pg_cancel_backend does not end the worker.
SELECT (creek.worker_status()->>'pid')::int AS wpid \gset
SELECT pg_cancel_backend(:wpid) IS NOT NULL;
SELECT pg_sleep(0.5);
SELECT public.expect_count('L8 worker survives pg_cancel_backend', 'SELECT (creek.worker_status()->>''pid'')::bigint', :wpid);

-- A canceled query, then a normal one gets its own answer.
SQL

# ---------------------------------------------------------------------------------------------------
# Review 2026-12-07.
run_sql review creek_admin <<'SQL'
\set QUIET 1
\pset tuples_only on
\pset format unaligned
-- R1: refreshes that fail while reading (the transaction's abort used to switch back to the freed
-- refresh context), each followed by more requests: the worker survives them all.
SELECT (creek.worker_status()->>'pid')::int AS wpid1 \gset
DO $$
BEGIN
    FOR i IN 1..40 LOOP
        BEGIN
            PERFORM creek.refresh('far');
            RAISE EXCEPTION 'R1 FAILED: refresh of far succeeded';
        EXCEPTION WHEN others THEN
            IF SQLERRM NOT LIKE '%cannot represent%' THEN RAISE; END IF;
        END;
        PERFORM count(*) FROM creek.cypher('far', 'MATCH (f:F) RETURN f.id');
        PERFORM creek.worker_status();
    END LOOP;
END $$;
SELECT public.expect_count('R1 worker survives 40 failed refreshes and 80 requests',
  'SELECT (creek.worker_status()->>''pid'')::bigint', :wpid1);

-- R2: partitions and inheritance children must be tables; privileges on the parent only.
\set pf :work '/people.csv'
CREATE EXTENSION file_fdw;
CREATE SERVER files FOREIGN DATA WRAPPER file_fdw;
CREATE TABLE pt(id bigint, name text) PARTITION BY RANGE (id);
CREATE TABLE pt1 PARTITION OF pt FOR VALUES FROM (1) TO (100);
CREATE TABLE pt2 PARTITION OF pt FOR VALUES FROM (100) TO (300) PARTITION BY RANGE (id);
CREATE TABLE pt21 PARTITION OF pt2 FOR VALUES FROM (100) TO (200);
INSERT INTO pt VALUES (1, 'a'), (2, 'b'), (150, 'c');
GRANT SELECT ON pt TO reader;
SELECT creek.create_graph('part');
SELECT creek.add_node_table('part', 'P', 'public.pt', 'id');
SELECT creek.refresh('part') IS NOT NULL;
SET ROLE reader;
SELECT public.expect_count('R2 partitioned table, SELECT on the parent only',
  $$SELECT (r->>'n')::bigint FROM creek.cypher('part', 'MATCH (p:P) RETURN count(*) AS n') r$$, 3);
RESET ROLE;
CREATE FOREIGN TABLE pt22 PARTITION OF pt2 FOR VALUES FROM (200) TO (300)
    SERVER files OPTIONS (filename :'pf', format 'csv', header 'true');
SELECT public.expect_error('R2 foreign sub-partition: refresh', $$SELECT creek.refresh('part')$$, 'pt22, a partition or inheritance child of pt, is not a table');
SELECT public.expect_error('R2 foreign sub-partition: mapping', $$SELECT creek.add_node_table('g', 'PT', 'public.pt', 'id')$$, 'is not a table');
SET ROLE reader;
SELECT public.expect_error('R2 foreign sub-partition: query', $$SELECT * FROM creek.cypher('part', 'RETURN 1')$$, 'is not a table');
RESET ROLE;
ALTER TABLE pt2 DETACH PARTITION pt22;
SELECT public.expect_count('R2 the old copy (3 rows) is served after the refused refresh',
  $$SELECT (r->>'n')::bigint FROM creek.cypher('part', 'MATCH (p:P) RETURN count(*) AS n') r$$, 3);
CREATE TABLE ih(id bigint, name text);
INSERT INTO ih VALUES (1, 'a');
SELECT creek.create_graph('inh');
SELECT creek.add_node_table('inh', 'I', 'public.ih', 'id');
SELECT creek.refresh('inh') IS NOT NULL;
CREATE FOREIGN TABLE ih_f () INHERITS (ih) SERVER files OPTIONS (filename :'pf', format 'csv', header 'true');
SELECT public.expect_error('R2 foreign inheritance child: refresh', $$SELECT creek.refresh('inh')$$, 'ih_f, a partition or inheritance child of ih, is not a table');
SELECT public.expect_error('R2 foreign inheritance child: mapping', $$SELECT creek.add_node_table('g', 'IH', 'public.ih', 'id')$$, 'is not a table');
SELECT public.expect_error('R2 foreign inheritance child: query', $$SELECT * FROM creek.cypher('inh', 'RETURN 1')$$, 'is not a table');
DROP FOREIGN TABLE ih_f;
SELECT public.expect_count('R2 inheritance: old copy served',
  $$SELECT (r->>'n')::bigint FROM creek.cypher('inh', 'MATCH (i:I) RETURN count(*) AS n') r$$, 1);
CREATE TABLE ih_c () INHERITS (ih);
INSERT INTO ih_c VALUES (2, 'b');
SELECT creek.refresh('inh') IS NOT NULL;
SELECT public.expect_count('R2 an ordinary inheritance child is read',
  $$SELECT (r->>'n')::bigint FROM creek.cypher('inh', 'MATCH (i:I) RETURN count(*) AS n') r$$, 2);

-- R3: only the graph's owner (or a superuser) refreshes it or changes its mapping.
SET ROLE reader;
SELECT public.expect_error('R3 a reader with SELECT cannot refresh', $$SELECT creek.refresh('g')$$, 'permission denied to refresh graph "g"');
SELECT public.expect_error('R3 a reader cannot drop', $$SELECT creek.drop_graph('g')$$, 'permission denied');
RESET ROLE;
CREATE ROLE gowner LOGIN;
GRANT INSERT, DELETE ON creek.graphs, creek.node_tables, creek.rel_tables TO gowner;
GRANT USAGE ON SEQUENCE creek.graph_generation TO gowner;
GRANT SELECT ON person TO gowner;
SET ROLE gowner;
SELECT creek.create_graph('owned');
SELECT creek.add_node_table('owned', 'Person', 'public.person', 'id');
SELECT creek.refresh('owned') IS NOT NULL;
SELECT public.expect_error('R3 an owner cannot change another role''s graph',
  $$SELECT creek.add_node_table('g', 'Y', 'public.person', 'id')$$, 'permission denied to change graph g');
SELECT public.expect_error('R3 an owner cannot refresh another role''s graph', $$SELECT creek.refresh('sec')$$, 'permission denied');
RESET ROLE;
SET ROLE reader;
SELECT public.expect_error('R3 reader cannot refresh a non-superuser''s graph', $$SELECT creek.refresh('owned')$$, 'permission denied to refresh graph "owned"');
SELECT public.expect_count('R3 reader still queries it',
  $$SELECT (r->>'n')::bigint FROM creek.cypher('owned', 'MATCH (p:Person) RETURN count(*) AS n') r$$, 200);
RESET ROLE;

-- R10: a graph redefined by DELETE + INSERT on creek.graphs is not served from the old copy.
SELECT creek.create_graph('re');
SELECT creek.add_node_table('re', 'Person', 'public.person', 'id');
SELECT creek.refresh('re') IS NOT NULL;
DELETE FROM creek.graphs WHERE name = 're';
INSERT INTO creek.graphs(name) VALUES ('re');
INSERT INTO creek.node_tables(graph, label, relid, key_column) VALUES ('re', 'Person', 'public.secret', 'id');
SELECT public.expect_error('R10 redefined graph: old copy not served',
  $$SELECT * FROM creek.cypher('re', 'MATCH (p:Person) RETURN count(*)')$$, 'not loaded');
SELECT creek.refresh('re') IS NOT NULL;
SELECT public.expect_count('R10 refreshed: the new definition',
  $$SELECT (r->>'n')::bigint FROM creek.cypher('re', 'MATCH (p:Person) RETURN count(*) AS n') r$$, 1);

-- R12: graph algorithms on the projected graph named after the graph. PageRank of a 15-node graph
-- without dangling nodes; expected top 10 from networkx (alpha 0.85, converged).
CREATE TABLE prn(id bigint PRIMARY KEY);
CREATE TABLE pre(src bigint, dst bigint);
INSERT INTO prn SELECT generate_series(1, 15);
INSERT INTO pre SELECT i, i % 15 + 1 FROM generate_series(1, 15) i;
INSERT INTO pre VALUES (1,5),(2,5),(3,5),(4,7),(6,7),(8,5),(9,12),(10,12),(11,5),(13,7),(14,12),(5,9),(7,1),(12,3),(2,8);
SELECT creek.create_graph('prg');
SELECT creek.add_node_table('prg', 'N', 'public.prn', 'id');
SELECT creek.add_rel_table('prg', 'E', 'public.pre', 'src', 'dst', 'N', 'N');
SELECT creek.refresh('prg') IS NOT NULL;
CREATE TEMP TABLE pr AS
SELECT (r->>'id')::bigint AS id, (r->>'rank')::float8 AS rank
FROM creek.cypher('prg', 'CALL page_rank(''prg'', maxIterations := 200, tolerance := 0.0) RETURN node.id AS id, rank') r;
SELECT CASE WHEN string_agg(id::text, ',' ORDER BY rank DESC) = '5,7,12,9,1,6,8,3,13,10'
            THEN 'PASS R12 PageRank top 10 order' ELSE 'FAIL R12 PageRank top 10: ' || string_agg(id::text || ':' || rank, ',' ORDER BY rank DESC) END
FROM (SELECT * FROM pr ORDER BY rank DESC LIMIT 10) t;
SELECT CASE WHEN abs(r5.rank / s.total - 0.140412) < 1e-4 AND abs(r10.rank / s.total - 0.051858) < 1e-4
            THEN 'PASS R12 PageRank values (normalized) match networkx'
            ELSE format('FAIL R12 PageRank values: node 5 %s, node 10 %s, sum %s', r5.rank, r10.rank, s.total) END
FROM (SELECT sum(rank) AS total FROM pr) s, pr r5, pr r10 WHERE r5.id = 5 AND r10.id = 10;
SELECT public.expect_count('R12 WCC: one component',
  $$SELECT count(DISTINCT r->>'c') FROM creek.cypher('prg', 'CALL wcc(''prg'') RETURN group_id AS c') r$$, 1);
SQL
grep -q "FAIL R12" "$WORK/review.out" && fail "R12"

# R9: creek.query_timeout_ms applies without a refresh (SIGHUP).
run_sql timeout creek_admin <<'SQL'
\set QUIET 1
\pset tuples_only on
\pset format unaligned
ALTER SYSTEM SET creek.query_timeout_ms = 1;
SELECT pg_reload_conf();
SELECT pg_sleep(1);
SELECT public.expect_error('R9 timeout after SIGHUP',
  $$SELECT count(*) FROM creek.cypher('g', 'MATCH (a:Person)-[:KNOWS*1..7]->(b) RETURN a.id, b.id')$$, '[Tt]ime');
ALTER SYSTEM RESET creek.query_timeout_ms;
SELECT pg_reload_conf();
SELECT pg_sleep(1);
SELECT public.expect_count('R9 timeout reset',
  $$SELECT (r->>'n')::bigint FROM creek.cypher('g', 'MATCH (p:Person) RETURN count(*) AS n') r$$, 200);
SQL

# A canceled query (statement_timeout while the worker streams 400k rows), then a normal one gets its own answer.
psql_as reader -A -t >"$WORK/cancel.out" 2>&1 <<'SQL'
SET statement_timeout = '50ms';
SELECT count(*) FROM creek.cypher('g', 'MATCH (a:Person)-[:KNOWS*1..7]->(b) RETURN a.id, b.id');
SQL
grep -q "statement timeout" "$WORK/cancel.out" || { cat "$WORK/cancel.out"; fail "canceled query not canceled"; }
got=$(scalar reader "SELECT r->>'n' FROM creek.cypher('g', 'MATCH (p:Person) WHERE p.id <= 42 RETURN count(*) AS n') r")
[ "$got" = 42 ] || fail "query after a cancel answered '$got'"
pass "canceled query, then a normal one answers 42"

# M4: a database that is not UTF8 is refused.
scalar creek_admin "CREATE DATABASE lat ENCODING 'LATIN1' TEMPLATE template0 LC_COLLATE 'C' LC_CTYPE 'C'" >/dev/null ||
    fail "create LATIN1 database"
"$PGBIN/psql" -X -q -h "$WORK" -p 5432 -U creek_admin -d lat -A -t -v ON_ERROR_STOP=1 >"$WORK/m4.out" 2>&1 <<'SQL'
CREATE EXTENSION creek;
SELECT creek.create_graph('x');
SELECT * FROM creek.cypher('x', 'RETURN 1');
SQL
grep -q "needs UTF8" "$WORK/m4.out" || { cat "$WORK/m4.out"; fail "M4 LATIN1 database not refused"; }
pass "M4 LATIN1 database: $(grep -o 'creek: the database encoding.*' "$WORK/m4.out")"

# M7: pg_dump keeps the graph definitions.
"$PGBIN/pg_dump" -h "$WORK" -p 5432 -U creek_admin -d postgres >"$WORK/dump.sql" 2>"$WORK/dump.err" || { cat "$WORK/dump.err"; fail "pg_dump"; }
grep -q '^COPY creek.graphs' "$WORK/dump.sql" && grep -qP '^many\t' "$WORK/dump.sql" &&
    grep -qP '^g\tKNOWS\tpublic.knows\tsrc\tdst' "$WORK/dump.sql" || fail "M7 pg_dump lacks the graph definitions"
pass "M7 pg_dump keeps creek.graphs, node_tables, rel_tables"

# ---------------------------------------------------------------------------------------------------
# Two sessions query at once.
two_sessions() {
    for s in 1 2; do
        (
            for i in $(seq 1 15); do
                echo "SELECT (r->>'n') FROM creek.cypher('g', 'MATCH (p:Person) WHERE p.id <= $((i * 10)) RETURN count(*) AS n') r;"
            done | psql_as reader -A -t >"$WORK/conc$s.out" 2>&1
        ) &
    done
    wait
    for s in 1 2; do
        want=$(seq 10 10 150 | tr '\n' ' ')
        got=$(tr '\n' ' ' <"$WORK/conc$s.out")
        [ "$got" = "$want" ] || fail "two sessions: session $s got '$got'"
    done
    pass "two sessions at once (15 queries each, answers in order)"
}
two_sessions

# H4: REPEATABLE READ in session A while session B maps a table A may not read and refreshes.
mkfifo "$WORK/a.fifo"
psql_as reader -A -t <"$WORK/a.fifo" >"$WORK/h4.out" 2>&1 &
APID=$!
exec 3>"$WORK/a.fifo"
echo "BEGIN ISOLATION LEVEL REPEATABLE READ;" >&3
echo "SELECT 'first', (r->>'n') FROM creek.cypher('g', 'MATCH (p:Person) RETURN count(*) AS n') r;" >&3
for _ in $(seq 1 50); do grep -q '^first' "$WORK/h4.out" && break; sleep 0.1; done
grep -q '^first|200' "$WORK/h4.out" || { cat "$WORK/h4.out"; fail "H4 first query"; }
scalar creek_admin "SELECT creek.add_node_table('g', 'Secret', 'public.secret', 'id')" >/dev/null || fail "H4 remap"
scalar creek_admin "SELECT creek.refresh('g') IS NOT NULL" >/dev/null || fail "H4 refresh"
echo "SELECT 'second', (r->>'n') FROM creek.cypher('g', 'MATCH (p:Person) RETURN count(*) AS n') r;" >&3
echo "COMMIT;" >&3
exec 3>&-
wait "$APID"
grep -q "permission denied for table secret" "$WORK/h4.out" || { cat "$WORK/h4.out"; fail "H4: the old snapshot let the query through"; }
pass "H4 REPEATABLE READ sees the new mapping: $(grep -o 'creek: permission denied.*' "$WORK/h4.out")"
# (two commands: the worker reads committed catalog rows only)
scalar creek_admin "DELETE FROM creek.node_tables WHERE graph = 'g' AND label = 'Secret'" >/dev/null || fail "H4 unmap"
scalar creek_admin "SELECT creek.refresh('g') IS NOT NULL" >/dev/null || fail "H4 refresh"

# L4: the worker exits while handling a request: the backend gets an error, not a hang. (The pid is read
# first: worker_status would queue behind the running query.)
WPID=$(scalar creek_admin "SELECT creek.worker_status()->>'pid'")
psql_as reader -A -t -c "SELECT count(*) FROM creek.cypher('g', 'MATCH (a:Person)-[:KNOWS*1..10]->(b) RETURN a.id, b.id')" \
    >"$WORK/l4.out" 2>&1 &
LPID=$!
sleep 0.5
scalar creek_admin "SELECT pg_terminate_backend($WPID, 10000)" >"$WORK/l4term.out" 2>&1
for _ in $(seq 1 300); do kill -0 "$LPID" 2>/dev/null || break; sleep 0.1; done
kill -0 "$LPID" 2>/dev/null && fail "L4: the backend still waits 30 s after the worker exited"
wait "$LPID"
if grep -q "exited while handling" "$WORK/l4.out"; then
    pass "L4 worker exit during a request: $(grep -o 'creek: .*' "$WORK/l4.out" | head -1)"
else
    cat "$WORK/l4.out"
    fail "L4: expected the worker-exited error"
fi

# H6: pg_terminate_backend ends the worker promptly after the huge-row error above (signals not left blocked).
run_sql h6 creek_admin <<'SQL'
\set QUIET 1
\pset tuples_only on
\pset format unaligned
SELECT creek.refresh('g') IS NOT NULL;
SELECT public.expect_error('H6 huge row again',
  $$SELECT * FROM creek.cypher('g', 'UNWIND range(1, 12000000) AS x RETURN collect(x) AS l')$$, 'larger than 64 MB');
SELECT CASE WHEN pg_terminate_backend((creek.worker_status()->>'pid')::int, 5000)
            THEN 'PASS H6 worker terminated within 5 s after the error' ELSE 'FAIL H6 worker did not exit' END;
SQL
grep -q "FAIL H6" "$WORK/h6.out" && fail "H6"

# DROP EXTENSION frees the copies.
run_sql dropext creek_admin <<'SQL'
\set QUIET 1
\pset tuples_only on
\pset format unaligned
SELECT creek.refresh('g') IS NOT NULL;
DROP EXTENSION creek;
CREATE EXTENSION creek;
SELECT CASE WHEN jsonb_array_length(creek.worker_status()->'graphs') = 0
            THEN 'PASS DROP EXTENSION freed the graphs' ELSE 'FAIL DROP EXTENSION left ' || (creek.worker_status()->'graphs')::text END;
SQL
grep -q "FAIL DROP" "$WORK/dropext.out" && fail "DROP EXTENSION"

# M2: a pre-existing creek schema owned by someone else blocks the install.
run_sql schemaowner creek_admin <<'SQL'
\set QUIET 1
\pset tuples_only on
\pset format unaligned
DROP EXTENSION creek;
DROP SCHEMA IF EXISTS creek;
CREATE SCHEMA creek AUTHORIZATION evil;
SELECT public.expect_error('M2 foreign creek schema', 'CREATE EXTENSION creek', 'not owned by');
SQL
echo "ALL CHECKS PASSED"
echo "creek_pg_security: PASS"
