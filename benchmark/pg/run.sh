#!/usr/bin/env bash
# creekdb vs Apache AGE vs plain PostgreSQL SQL over the same tables, one graph size per run.
#
#   benchmark/pg/run.sh <edges>        edges: 100000 | 1000000 | 10000000 (any number works)
#
# Env: REPS (10), WARMUP (2), TIMEOUT_MS (60000), THREADS (16, Q7), GPU_MB (1024, creek worker),
#      PGBIN, EXT (private extension tree, default <repo>/build/pgext: stage_creek.sh, build_age.sh),
#      OUT (results dir, default benchmark/pg/results/<edges>_<date>).
# Writes $OUT/results.csv, $OUT/summary.md, $OUT/crosscheck.txt. Everything else (data files,
# server, result rows) lives in one mktemp -d directory that is removed at the end.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
EDGES=${1:?usage: run.sh <edges>}
REPS=${REPS:-10}
WARMUP=${WARMUP:-2}
TIMEOUT_MS=${TIMEOUT_MS:-60000}
THREADS=${THREADS:-16}
GPU_MB=${GPU_MB:-1024}
OUT=${OUT:-$HERE/results/${EDGES}_$(date +%Y%m%d_%H%M)}
DRV=$REPO/build/pgbench/pgdrv
PGDIR=${PGBIN:-$HOME/miniforge3/envs/creekdb-pg/bin}/..

source "$HERE/server.sh"
trap pg_stop EXIT
trap 'exit 1' INT TERM
die() { echo "run.sh: $*" >&2; [ -n "${WORK:-}" ] && tail -n 30 "$WORK/server.log" 2>/dev/null; exit 1; }

mkdir -p "$OUT" "$(dirname "$DRV")"
gcc -O2 -Wall -std=gnu11 -I"$PGDIR/include" -o "$DRV" "$HERE/pgdrv.c" -L"$PGDIR/lib" \
    -Wl,-rpath,"$PGDIR/lib" -lpq -lpthread || die "driver build"

gpu_snapshot() {   # gpu_snapshot <label>
    {
        echo "## nvidia-smi $1 ($(date '+%F %T'))"
        nvidia-smi --query-gpu=index,name,driver_version,memory.used,memory.total,utilization.gpu --format=csv
        nvidia-smi --query-compute-apps=pid,used_memory --format=csv
    } >>"$OUT/gpu.txt" 2>&1
}
: >"$OUT/gpu.txt"
gpu_snapshot before

# creek.query_timeout_ms = the statement timeout: a cancelled backend does not stop the worker.
CREEK_QUERY_TIMEOUT_MS=$TIMEOUT_MS pg_start "$GPU_MB" || die "server start"
mkdir -p "$WORK/gen" "$WORK/jobs" "$WORK/res"

t() { date +%s.%N; }
ms() { python3 -c "print(round(($2 - $1) * 1000, 1))"; }
LOADS="$OUT/loads.csv"
echo "system,step,ms,detail" >"$LOADS"

T0=$(t); python3 "$HERE/gen_graph.py" "$EDGES" "$WORK/gen" || die "generator"; T1=$(t)
echo "data,generate,$(ms "$T0" "$T1"),gen_graph.py" >>"$LOADS"
cp "$WORK/gen/params.json" "$OUT/params.json"

T0=$(t)
"${PSQL[@]}" <<SQL || die "copy"
CREATE EXTENSION creek;
CREATE EXTENSION age;
CREATE TABLE person(id bigint PRIMARY KEY, name text, age int, created_at timestamptz);
CREATE TABLE knows(src bigint, dst bigint, since timestamptz, weight float8);
\copy person FROM '$WORK/gen/person.tsv'
\copy knows FROM '$WORK/gen/knows.tsv'
SQL
T1=$(t); echo "postgres,copy,$(ms "$T0" "$T1"),COPY person + knows (person PK built during COPY)" >>"$LOADS"
T0=$(t)
"${PSQL[@]}" -c "CREATE INDEX knows_src ON knows(src)" -c "CREATE INDEX knows_dst ON knows(dst)" \
    -c "ANALYZE person" -c "ANALYZE knows" >/dev/null || die "indexes"
T1=$(t); echo "sql,indexes,$(ms "$T0" "$T1"),knows(src) knows(dst) + ANALYZE" >>"$LOADS"

"${PSQL[@]}" -q -c "SELECT creek.create_graph('g')" \
    -c "SELECT creek.add_node_table('g', 'Person', 'public.person', 'id')" \
    -c "SELECT creek.add_rel_table('g', 'KNOWS', 'public.knows', 'src', 'dst', 'Person', 'Person')" >/dev/null ||
    die "creek mapping"
T0=$(t)
REFRESH=$("${PSQL[@]}" -At -c "SELECT creek.refresh('g')") || die "creek refresh"
T1=$(t); echo "creek,refresh,$(ms "$T0" "$T1"),\"${REFRESH//\"/\"\"}\"" >>"$LOADS"
# creek.refresh also projects the graph under its own name, for Q8 page_rank('g').
T0=$(t)
"${PSQL[@]}" -f "$HERE/load_age.sql" >/dev/null || die "AGE load"
T1=$(t); echo "age,create_graph,$(ms "$T0" "$T1"),load_age.sql: vertices + edges + 4 indexes + ANALYZE" >>"$LOADS"
"${PSQL[@]}" -At -c "SELECT creek.worker_status()" >"$OUT/worker_status.json"
gpu_snapshot "after load (creek worker pid $(python3 -c "import json;print(json.load(open('$OUT/worker_status.json'))['pid'])"))"

python3 "$HERE/make_jobs.py" "$WORK/gen/params.json" "$WORK/jobs" || die "make_jobs"
echo "Q1-Q6, Q8: warm-up $WARMUP, $REPS repetitions, timeout $TIMEOUT_MS ms"
"$DRV" seq "$WORK/jobs/jobs.tsv" "$OUT/seq.csv" "$WORK/res" "$TIMEOUT_MS" "$WARMUP" "$REPS" || die "pgdrv seq"
echo "Q7: 1,000 Q2 statements, $THREADS sessions"
for s in creek creek_inline age sql; do
    # warm-up: the first 32 statements once, not measured
    head -n 32 "$WORK/jobs/q7.$s.txt" >"$WORK/jobs/q7w.$s.txt"
    "$DRV" conc "$WORK/jobs/q7w.$s.txt" "$WORK/q7w.$s.csv" /dev/null "$TIMEOUT_MS" "$THREADS" "$s" 2>/dev/null
    "$DRV" conc "$WORK/jobs/q7.$s.txt" "$WORK/q7.$s.csv" "$WORK/res/q7.$s.txt" "$TIMEOUT_MS" "$THREADS" "$s" ||
        die "pgdrv conc $s"
done
gpu_snapshot after
cat "$WORK"/q7.{creek,creek_inline,age,sql}.csv | awk 'NR == 1 || !/^label/' >"$OUT/q7.csv"
cp "$WORK/jobs/not_expressible.csv" "$OUT/"
cp "$WORK/jobs/jobs.tsv" "$OUT/queries.tsv"
python3 "$HERE/summarize.py" "$OUT" "$WORK/res" "$EDGES" "$REPS" "$WARMUP" "$TIMEOUT_MS" "$THREADS" || die "summarize"
echo "results in $OUT"
