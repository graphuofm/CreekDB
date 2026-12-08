#!/usr/bin/env bash
# creek_pg batch test: creek.cypher parameters, and cross-session batching in the worker. A private
# PostgreSQL server (unix socket only, in a mktemp -d directory) with creek preloaded.
#   P1-P9  parameters: types, lists, errors, the answer equals the same query with the value inlined
#   B1     16 sessions x 60 parameterized queries of three shapes at once (one row, many rows, ORDER BY
#          + LIMIT per set): every answer equals plain SQL, row order included; worker_status shows
#          batched executions
#   B2     a set that fails alone (CAST of a bad string) fails only its own request inside batches
#   B3     roles mixed (a superuser and a reader share batches; a role without SELECT is refused)
#   B4-B6  sessions held behind a refresh so they surely batch: a missing parameter fails each member
#          as alone; EXPLAIN with parameters (not batchable) answers each; a role the worker refuses
#          (copy holds a table it cannot read) fails alone, the others get rows
#   B7     calls canceled after the worker took them (same drain as a waiting refresh) do not run
#   B8     list parameters of different lengths in one batch
#
#   creek_pg_batch_test.sh <postgres bindir> <creek build tree with lib/ and share/extension/>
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

WORK=$(mktemp -d "${TMPDIR:-/tmp}/creek_pgb.XXXXXX") || exit 1
DATA="$WORK/data"
STARTED=0
cleanup() {
    # A failure while a holder session keeps a lock: close our fifo ends and stop the server first (that
    # ends the psql children), only then wait for them.
    exec 4>&- 5>&-
    if [ "$STARTED" = 1 ]; then
        "$PGBIN/pg_ctl" -D "$DATA" -m fast -w -t 60 stop >/dev/null 2>&1 ||
            "$PGBIN/pg_ctl" -D "$DATA" -m immediate -w stop >/dev/null 2>&1
    fi
    kill $(jobs -p) 2>/dev/null
    wait 2>/dev/null
    # Remove only the directory mktemp made, and only if it still looks like it.
    case "$WORK" in
        */creek_pgb.??????) [ -d "$WORK" ] && find "$WORK" -depth -delete ;;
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
max_connections = 60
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

PSQL=("$PGBIN/psql" -X -q -h "$WORK" -p 5432 -d postgres)
ADMIN=("${PSQL[@]}" -U creek_admin -v ON_ERROR_STOP=1)

"${ADMIN[@]}" >"$WORK/setup.out" 2>&1 <<'SQL' || { cat "$WORK/setup.out"; fail "setup"; }
CREATE EXTENSION creek;
CREATE TABLE person(id bigint PRIMARY KEY, name text, score float8);
CREATE TABLE knows(src bigint, dst bigint);
-- 2000 people, 4 edges each minus self loops, parallel edges for every 50th person.
INSERT INTO person SELECT i, 'p' || i, i / 8.0 FROM generate_series(1, 2000) i;
INSERT INTO knows
SELECT i, d FROM generate_series(1, 2000) i, generate_series(1, 4) j,
    LATERAL (SELECT ((i * 31 + j * 977) % 2000) + 1 AS d) x WHERE d <> i;
INSERT INTO knows SELECT src, dst FROM knows WHERE src % 50 = 0;
SELECT creek.create_graph('g');
SELECT creek.add_node_table('g', 'Person', 'public.person', 'id');
SELECT creek.add_rel_table('g', 'KNOWS', 'public.knows', 'src', 'dst', 'Person', 'Person');
SELECT creek.refresh('g');
CREATE ROLE reader LOGIN;
CREATE ROLE noread LOGIN;
GRANT USAGE ON SCHEMA creek TO reader, noread;
GRANT SELECT ON person, knows TO reader;
SQL

# ---- P: parameters ---------------------------------------------------------------------------
"${ADMIN[@]}" >"$WORK/params.out" 2>&1 <<'SQL'
\pset tuples_only on
\pset format unaligned
CREATE FUNCTION pg_temp.same(label text, a text, b text) RETURNS text LANGUAGE plpgsql AS $f$
DECLARE diff bigint; n bigint;
BEGIN
    EXECUTE format('SELECT count(*) FROM (%s) x', a) INTO n;
    EXECUTE format('SELECT count(*) FROM (((%s) EXCEPT ALL (%s)) UNION ALL ((%s) EXCEPT ALL (%s))) x', a, b, b, a)
        INTO diff;
    IF diff <> 0 OR n = 0 THEN RAISE EXCEPTION '% FAILED: % rows, % differ', label, n, diff; END IF;
    RETURN format('PASS %s (%s rows)', label, n);
END $f$;
CREATE FUNCTION pg_temp.expect_error(label text, stmt text, pattern text) RETURNS text LANGUAGE plpgsql AS $f$
BEGIN
    BEGIN EXECUTE stmt;
    EXCEPTION WHEN others THEN
        IF SQLERRM ~ pattern THEN RETURN format('PASS %s: %s', label, SQLERRM); END IF;
        RAISE EXCEPTION '% FAILED: wrong error: %', label, SQLERRM;
    END;
    RAISE EXCEPTION '% FAILED: no error', label;
END $f$;
SELECT pg_temp.same('P1 int parameter',
    $q$SELECT (r->>'id')::bigint FROM creek.cypher('g', 'MATCH (a:Person)-[:KNOWS]->(b:Person) WHERE a.id = $s RETURN b.id AS id', '{"s": 100}') r$q$,
    $q$SELECT dst FROM knows WHERE src = 100$q$);
SELECT pg_temp.same('P2 string parameter',
    $q$SELECT (r->>'id')::bigint FROM creek.cypher('g', 'MATCH (a:Person) WHERE a.name = $n RETURN a.id AS id', '{"n": "p77"}') r$q$,
    $q$SELECT 77::bigint$q$);
SELECT pg_temp.same('P3 double parameter',
    $q$SELECT (r->>'id')::bigint FROM creek.cypher('g', 'MATCH (a:Person) WHERE a.score >= $x AND a.id < 40 RETURN a.id AS id', '{"x": 2.5}') r$q$,
    $q$SELECT id FROM person WHERE score >= 2.5 AND id < 40$q$);
SELECT pg_temp.same('P4 list parameter',
    $q$SELECT (r->>'id')::bigint FROM creek.cypher('g', 'MATCH (a:Person) WHERE a.id IN $ids RETURN a.id AS id', '{"ids": [3, 5, 8, 13]}') r$q$,
    $q$SELECT unnest(ARRAY[3, 5, 8, 13])::bigint$q$);
SELECT pg_temp.same('P5 several parameters, bool and null',
    $q$SELECT (r->>'v')::text FROM creek.cypher('g', 'RETURN $b AS b, $z IS NULL AS v, $s + 1 AS w', '{"b": true, "z": null, "s": 41}') r$q$,
    $q$SELECT 'true'::text$q$);
SELECT pg_temp.same('P6 no params argument and NULL params',
    $q$SELECT r FROM creek.cypher('g', 'RETURN 1 AS one', NULL) r$q$,
    $q$SELECT r FROM creek.cypher('g', 'RETURN 1 AS one') r$q$);
SELECT pg_temp.expect_error('P7 params not an object',
    $q$SELECT * FROM creek.cypher('g', 'RETURN $s AS s', '[1]')$q$, 'must be a JSON object');
SELECT pg_temp.expect_error('P8 integer out of range',
    $q$SELECT * FROM creek.cypher('g', 'RETURN $s AS s', '{"s": 123456789012345678901234567890}')$q$, 'out of range');
SELECT pg_temp.expect_error('P9 missing parameter',
    $q$SELECT * FROM creek.cypher('g', 'RETURN $s AS s', '{"t": 1}')$q$, '.');
SQL
cat "$WORK/params.out"
grep -q FAILED "$WORK/params.out" && fail "parameters"
[ "$(grep -c '^PASS' "$WORK/params.out")" = 9 ] || fail "parameters: expected 9 PASS lines"

batches() {
    "${ADMIN[@]}" -At -c "SELECT (creek.worker_status()->>'batches')::bigint" || fail "worker_status"
}
B0=$(batches)

# ---- B1: concurrent sessions ------------------------------------------------------------------
# Shape 0: one row (out-degree); 1: many rows (out-neighbours); 2: ORDER BY id DESC, id2 LIMIT 3 per
# set (ordinality is compared). Every line: shape|start|ordinal|value.
SESSIONS=16
PER=60
for c in $(seq 1 $SESSIONS); do
    {
        echo '\pset tuples_only on'
        echo '\pset format unaligned'
        for i in $(seq 1 $PER); do
            s=$(( (c * 131 + i * 37) % 2000 + 1 ))
            case $(( i % 3 )) in
                0) echo "SELECT 0, $s, o, (v->>'n') FROM creek.cypher('g', 'MATCH (a:Person)-[:KNOWS]->(b:Person) WHERE a.id = \$s RETURN count(*) AS n', '{\"s\": $s}') WITH ORDINALITY AS r(v, o);" ;;
                1) echo "SELECT 1, $s, 0, (v->>'id') FROM creek.cypher('g', 'MATCH (a:Person)-[:KNOWS]->(b:Person) WHERE a.id = \$s RETURN b.id AS id', '{\"s\": $s}') AS r(v);" ;;
                2) echo "SELECT 2, $s, o, (v->>'id') FROM creek.cypher('g', 'MATCH (a:Person)-[:KNOWS]->(b:Person)-[:KNOWS]->(c:Person) WHERE a.id = \$s RETURN c.id AS id ORDER BY id DESC LIMIT 3', '{\"s\": $s}') WITH ORDINALITY AS r(v, o);" ;;
            esac
        done
    } >"$WORK/b1_$c.sql"
    {
        echo '\pset tuples_only on'
        echo '\pset format unaligned'
        for i in $(seq 1 $PER); do
            s=$(( (c * 131 + i * 37) % 2000 + 1 ))
            case $(( i % 3 )) in
                0) echo "SELECT 0, $s, 1, count(*) FROM knows WHERE src = $s;" ;;
                1) echo "SELECT 1, $s, 0, dst FROM knows WHERE src = $s;" ;;
                2) echo "SELECT 2, $s, row_number() OVER (ORDER BY c DESC), c FROM (SELECT k2.dst AS c FROM knows k1 JOIN knows k2 ON k2.src = k1.dst WHERE k1.src = $s ORDER BY c DESC LIMIT 3) x;" ;;
            esac
        done
    } >"$WORK/b1_expect_$c.sql"
done
for c in $(seq 1 $SESSIONS); do
    "${PSQL[@]}" -U creek_admin -v ON_ERROR_STOP=1 -f "$WORK/b1_$c.sql" >"$WORK/b1_$c.out" 2>&1 &
done
wait
for c in $(seq 1 $SESSIONS); do
    "${ADMIN[@]}" -f "$WORK/b1_expect_$c.sql" >"$WORK/b1_expect_$c.out" 2>&1 || fail "B1 expected answers"
done
cat "$WORK"/b1_[0-9]*.out | sort >"$WORK/b1_got"
cat "$WORK"/b1_expect_*.out | sort >"$WORK/b1_want"
if ! cmp -s "$WORK/b1_got" "$WORK/b1_want"; then
    diff "$WORK/b1_got" "$WORK/b1_want" | head -20
    fail "B1: concurrent answers differ from SQL"
fi
B1=$(batches)
echo "PASS B1 $SESSIONS sessions x $PER queries: $(wc -l <"$WORK/b1_got") rows equal SQL; batched executions $B0 -> $B1"
[ "$B1" -gt "$B0" ] || fail "B1: no batched execution happened"

# ---- B2: a set failing alone inside batches ----------------------------------------------------
for c in $(seq 1 12); do
    v=7; [ $(( c % 3 )) = 0 ] && v=abc
    {
        for i in $(seq 1 30); do
            echo "SELECT 'x=' || (r->>'x') FROM creek.cypher('g', 'RETURN CAST(\$v AS INT64) AS x', '{\"v\": \"$v\"}') r;"
        done
    } >"$WORK/b2_$c.sql"
    "${PSQL[@]}" -U creek_admin -At -f "$WORK/b2_$c.sql" >"$WORK/b2_$c.out" 2>&1 &
done
wait
OK2=0
for c in $(seq 1 12); do
    if [ $(( c % 3 )) = 0 ]; then
        [ "$(grep -c 'ERROR' "$WORK/b2_$c.out")" = 30 ] || { cat "$WORK/b2_$c.out" | head; fail "B2: session $c (bad value) should fail 30 times"; }
        grep -q 'x=' "$WORK/b2_$c.out" && fail "B2: session $c got a row for a bad value"
    else
        [ "$(grep -c '^x=7$' "$WORK/b2_$c.out")" = 30 ] || { head "$WORK/b2_$c.out"; fail "B2: session $c (good value) should get 30 rows"; }
        OK2=$((OK2 + 1))
    fi
done
B2=$(batches)
echo "PASS B2 failing sets fail alone: 4 sessions x 30 errors, $OK2 sessions x 30 rows; batched executions $B1 -> $B2"

# ---- B3: roles mixed in one batch -------------------------------------------------------------
for c in $(seq 1 12); do
    role=reader; [ $(( c % 4 )) = 0 ] && role=noread; [ $(( c % 4 )) = 1 ] && role=creek_admin
    {
        for i in $(seq 1 30); do
            echo "SELECT 'n=' || (r->>'n') FROM creek.cypher('g', 'MATCH (a:Person)-[:KNOWS]->(b:Person) WHERE a.id = \$s RETURN count(*) AS n', '{\"s\": 100}') r;"
        done
    } >"$WORK/b3_$c.sql"
    "${PSQL[@]}" -U $role -At -f "$WORK/b3_$c.sql" >"$WORK/b3_$c.out" 2>&1 &
done
wait
N100=$("${ADMIN[@]}" -At -c "SELECT count(*) FROM knows WHERE src = 100")
for c in $(seq 1 12); do
    if [ $(( c % 4 )) = 0 ]; then
        [ "$(grep -c 'permission denied' "$WORK/b3_$c.out")" = 30 ] || { head "$WORK/b3_$c.out"; fail "B3: noread session $c should be refused 30 times"; }
    else
        [ "$(grep -c "^n=$N100\$" "$WORK/b3_$c.out")" = 30 ] || { head "$WORK/b3_$c.out"; fail "B3: reader session $c should get 30 answers"; }
    fi
done
echo "PASS B3 roles mixed: readers answered, noread refused; batched executions $B2 -> $(batches)"

# ---- B4-B6: batches made certain by holding the worker behind a refresh -----------------------
# g2 maps 1.5M edge rows: its refresh keeps the worker busy while the sessions queue, so they are taken
# together. g4 maps person, knows and secret, is refreshed, then secret is unmapped: the role `partial`
# passes the backend's check (current mapping) but not the worker's (the loaded copy holds secret).
"${ADMIN[@]}" >"$WORK/hold.out" 2>&1 <<'SQL' || { cat "$WORK/hold.out"; fail "B4 setup"; }
CREATE TABLE big_knows(src bigint, dst bigint);
INSERT INTO big_knows SELECT (i % 2000) + 1, ((i * 7) % 2000) + 1 FROM generate_series(1, 1500000) i;
SELECT creek.create_graph('g2');
SELECT creek.add_node_table('g2', 'Person', 'public.person', 'id');
SELECT creek.add_rel_table('g2', 'KNOWS', 'public.big_knows', 'src', 'dst', 'Person', 'Person');
CREATE TABLE secret(id bigint PRIMARY KEY);
INSERT INTO secret VALUES (1);
SELECT creek.create_graph('g4');
SELECT creek.add_node_table('g4', 'Person', 'public.person', 'id');
SELECT creek.add_node_table('g4', 'Secret', 'public.secret', 'id');
SELECT creek.add_rel_table('g4', 'KNOWS', 'public.knows', 'src', 'dst', 'Person', 'Person');
SELECT creek.refresh('g4');
DELETE FROM creek.node_tables WHERE graph = 'g4' AND label = 'Secret';
CREATE ROLE partial LOGIN;
GRANT USAGE ON SCHEMA creek TO partial;
GRANT SELECT ON person, knows TO partial;
SQL
# hold <phase>: a session locks big_knows (SHARE UPDATE EXCLUSIVE, as refresh takes it), then a refresh
# of g2 makes the worker wait for that lock; release waits until <n> creek.cypher calls are queued, then
# commits: the worker finishes the refresh and takes the queued calls together.
hold() {
    rm -f "$WORK/hold.fifo"
    mkfifo "$WORK/hold.fifo"
    "${PSQL[@]}" -U creek_admin -At <"$WORK/hold.fifo" >"$WORK/holder_$1.out" 2>&1 5>&- &
    HOLDER=$!
    exec 4>"$WORK/hold.fifo"
    echo "BEGIN; LOCK TABLE big_knows IN SHARE UPDATE EXCLUSIVE MODE; SELECT 'locked';" >&4
    for _ in $(seq 1 100); do grep -q '^locked' "$WORK/holder_$1.out" && break; sleep 0.05; done
    "${ADMIN[@]}" -At -c "SELECT creek.refresh('g2')->>'total_ms'" >"$WORK/hold_$1.out" 2>&1 4>&- 5>&- &
    REFRESH=$!
    for _ in $(seq 1 200); do
        [ "$("${ADMIN[@]}" -At -c "SELECT count(*) FROM pg_locks WHERE NOT granted AND relation = 'big_knows'::regclass")" -ge 1 ] && break
        sleep 0.05
    done
}
release() {   # release <n> (background children must not hold fd 4: the holder would never see EOF)
    for _ in $(seq 1 200); do
        [ "$("${ADMIN[@]}" -At -c "SELECT count(*) FROM pg_stat_activity WHERE state = 'active' AND query LIKE '%creek.cypher(''g%' AND pid <> pg_backend_pid()")" -ge "$1" ] && break
        sleep 0.05
    done
    echo "COMMIT;" >&4
    exec 4>&-
    wait "$HOLDER" "$REFRESH"
}
# B4: a misspelled parameter name fails each request as it does alone (it used to bind NULL in a batch).
B3=$(batches)
hold b4
for c in $(seq 1 8); do
    "${PSQL[@]}" -U creek_admin -At -c "SELECT r FROM creek.cypher('g', 'MATCH (a:Person) WHERE a.id = \$s RETURN a.id AS id', '{\"S\": $c}') r" \
        >"$WORK/b4_$c.out" 2>&1 4>&- 5>&- &
done
release 8
wait
B4=$(batches)
for c in $(seq 1 8); do
    grep -q 'Parameter s not found' "$WORK/b4_$c.out" || { cat "$WORK/b4_$c.out"; fail "B4: session $c should fail with 'Parameter s not found'"; }
done
[ "$B4" -gt "$B3" ] || fail "B4: the held sessions did not form a batch"
echo "PASS B4 missing parameter fails every member of a batch alone (batches $B3 -> $B4)"
# B5: EXPLAIN with parameters (the engine does not batch it): each request still gets its plan.
hold b5
for c in $(seq 1 8); do
    "${PSQL[@]}" -U creek_admin -At -c "SELECT count(*) > 0 FROM creek.cypher('g', 'EXPLAIN MATCH (a:Person) WHERE a.id = \$s RETURN a.id', '{\"s\": $c}') r" \
        >"$WORK/b5_$c.out" 2>&1 4>&- 5>&- &
done
release 8
wait
B5=$(batches)
for c in $(seq 1 8); do
    grep -q '^t$' "$WORK/b5_$c.out" || { cat "$WORK/b5_$c.out"; fail "B5: EXPLAIN in session $c failed"; }
done
[ "$B5" -gt "$B4" ] || fail "B5: the held sessions did not form a batch"
echo "PASS B5 EXPLAIN with parameters: a batch failing as a whole runs its members alone (batches $B4 -> $B5)"
# B6: one batch with a role the worker refuses: the others still get their rows.
hold b6
for c in $(seq 1 8); do
    role=creek_admin; [ $(( c % 2 )) = 0 ] && role=partial
    "${PSQL[@]}" -U $role -At -c "SELECT 'n=' || (r->>'n') FROM creek.cypher('g4', 'MATCH (a:Person)-[:KNOWS]->(b:Person) WHERE a.id = \$s RETURN count(*) AS n', '{\"s\": 100}') r" \
        >"$WORK/b6_$c.out" 2>&1 4>&- 5>&- &
done
release 8
wait
for c in $(seq 1 8); do
    if [ $(( c % 2 )) = 0 ]; then
        grep -q 'permission denied for table secret' "$WORK/b6_$c.out" || { cat "$WORK/b6_$c.out"; fail "B6: partial session $c should be refused by the worker"; }
    else
        grep -q "^n=$N100\$" "$WORK/b6_$c.out" || { cat "$WORK/b6_$c.out"; fail "B6: admin session $c should get its answer"; }
    fi
done
B6=$(batches)
[ "$B6" = "$B5" ] || fail "B6: the shared check should have failed and the members run alone"
echo "PASS B6 roles mixed in the worker: the shared check fails, each runs alone: refused role gets its error, the others their rows"

# B7: requests canceled after the worker took them are not run. Drain 1 = refresh g2 (waits for lock 1);
# meanwhile refresh g5 (waits for lock 2) and then 8 calls queue up and form drain 2. Lock 1 goes; once the
# worker waits for lock 2 inside drain 2, 4 of the calls are canceled; lock 2 goes: only 4 run.
"${ADMIN[@]}" -q -c "CREATE TABLE slow_t(id bigint PRIMARY KEY)" -c "INSERT INTO slow_t VALUES (1)" \
    -c "SELECT creek.create_graph('g5')" -c "SELECT creek.add_node_table('g5', 'S', 'public.slow_t', 'id')" >/dev/null ||
    fail "B7 setup"
rm -f "$WORK/h2.fifo"; mkfifo "$WORK/h2.fifo"
"${PSQL[@]}" -U creek_admin -At <"$WORK/h2.fifo" >"$WORK/h2.out" 2>&1 4>&- &
exec 5>"$WORK/h2.fifo"
echo "BEGIN; LOCK TABLE slow_t IN SHARE UPDATE EXCLUSIVE MODE; SELECT 'locked';" >&5
for _ in $(seq 1 100); do grep -q '^locked' "$WORK/h2.out" && break; sleep 0.05; done
R0=$("${ADMIN[@]}" -At -c "SELECT (creek.worker_status()->>'batched_requests')::bigint")
hold b7
"${ADMIN[@]}" -At -c "SELECT creek.refresh('g5') IS NOT NULL" >"$WORK/b7_refresh.out" 2>&1 4>&- 5>&- &
for _ in $(seq 1 200); do   # the g5 refresh is queued before any of the calls
    [ "$("${ADMIN[@]}" -At -c "SELECT count(*) FROM pg_stat_activity WHERE state = 'active' AND query LIKE 'SELECT creek.refresh(''g5'')%'")" = 1 ] && break
    sleep 0.05
done
sleep 0.1
for c in $(seq 1 8); do
    "${PSQL[@]}" -U creek_admin -At \
        -c "SELECT 'n=' || (r->>'n'), pg_backend_pid() FROM creek.cypher('g', 'MATCH (a:Person)-[:KNOWS]->(b:Person) WHERE a.id = \$s RETURN count(*) AS n', '{\"s\": $c}') r" \
        -c "SELECT 'session $c'" >"$WORK/b7_$c.out" 2>&1 4>&- 5>&- &
done
release 8
# drain 2 is taken once the worker waits for lock 2 (slow_t); then cancel 4 of the calls
for _ in $(seq 1 200); do
    [ "$("${ADMIN[@]}" -At -c "SELECT count(*) FROM pg_locks WHERE NOT granted AND relation = 'slow_t'::regclass")" -ge 1 ] && break
    sleep 0.05
done
[ "$("${ADMIN[@]}" -At -c "SELECT count(*) FROM pg_locks WHERE NOT granted AND relation = 'slow_t'::regclass")" -ge 1 ] ||
    fail "B7: the worker never waited for the lock on slow_t"
CANCELED=$("${ADMIN[@]}" -At -c "SELECT count(pg_cancel_backend(pid)) FROM (SELECT pid FROM pg_stat_activity WHERE state = 'active' AND query LIKE '%''{\"s\": _}''%' AND query ~ '\"s\": [1-4]}' ORDER BY pid) x")
[ "$CANCELED" = 4 ] || fail "B7: canceled $CANCELED calls, expected 4"
for _ in $(seq 1 100); do [ "$(cat "$WORK"/b7_[1-4].out 2>/dev/null | grep -c 'canceling statement')" = 4 ] && break; sleep 0.05; done
echo "COMMIT;" >&5
exec 5>&-
wait
for c in $(seq 1 4); do
    grep -q 'canceling statement' "$WORK/b7_$c.out" || { cat "$WORK/b7_$c.out"; fail "B7: session $c was not canceled"; }
done
for c in $(seq 5 8); do
    want=$("${ADMIN[@]}" -At -c "SELECT count(*) FROM knows WHERE src = $c")
    grep -q "^n=$want|" "$WORK/b7_$c.out" || { cat "$WORK/b7_$c.out"; fail "B7: session $c should get its answer"; }
done
R1=$("${ADMIN[@]}" -At -c "SELECT (creek.worker_status()->>'batched_requests')::bigint")
[ $((R1 - R0)) = 4 ] || fail "B7: $((R1 - R0)) requests ran in batches, expected 4 (the canceled ones must not run)"
echo "PASS B7 calls canceled after the worker took them are skipped: batched requests $R0 -> $R1"

# B8: list parameters of different lengths share one batch; each answer equals SQL.
B7=$(batches)
hold b8
for c in 1 2 3 4; do
    case $c in 1) l='[5]' ;; 2) l='[5, 7, 9]' ;; 3) l='[11, 13, 17, 19, 23]' ;; 4) l='[2, 3]' ;; esac
    "${PSQL[@]}" -U creek_admin -At -c "SELECT (r->>'id')::bigint FROM creek.cypher('g', 'MATCH (a:Person)-[:KNOWS]->(b:Person) WHERE a.id IN \$ids RETURN b.id AS id', '{\"ids\": $l}') r ORDER BY 1" \
        >"$WORK/b8_$c.out" 2>&1 4>&- 5>&- &
    echo "SELECT dst FROM knows WHERE src = ANY('{${l:1:-1}}'::bigint[]) ORDER BY 1;" >"$WORK/b8_want_$c.sql"
done
release 4
wait
B8=$(batches)
for c in 1 2 3 4; do
    "${ADMIN[@]}" -At -f "$WORK/b8_want_$c.sql" >"$WORK/b8_want_$c.out" || fail "B8 expected"
    cmp -s "$WORK/b8_$c.out" "$WORK/b8_want_$c.out" || { diff "$WORK/b8_$c.out" "$WORK/b8_want_$c.out" | head; fail "B8: list session $c differs from SQL"; }
done
[ "$B8" = $((B7 + 1)) ] || fail "B8: expected one batch, batches $B7 -> $B8"
echo "PASS B8 lists of lengths 1, 2, 3, 5 in one batch equal SQL"

PID=$("${ADMIN[@]}" -At -c "SELECT creek.worker_status()->>'pid'")
grep -q "terminated by signal" "$WORK/server.log" && fail "a process crashed"
echo "worker pid $PID; all batch tests passed"
