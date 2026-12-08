# Sourced by run.sh: private PostgreSQL server in a mktemp -d directory, unix socket only, creek and
# AGE preloaded from the private extension tree. Sets WORK, DATA, PSQL; pg_stop is called on exit.
PGBIN=${PGBIN:-$HOME/miniforge3/envs/creekdb-pg/bin}
EXT=${EXT:-$REPO/build/pgext}
PG_STARTED=0

pg_stop() {
    if [ "$PG_STARTED" = 1 ]; then
        "$PGBIN/pg_ctl" -D "$DATA" -m fast -w -t 120 stop >/dev/null 2>&1 ||
            "$PGBIN/pg_ctl" -D "$DATA" -m immediate -w stop >/dev/null 2>&1
        PG_STARTED=0
    fi
    # Remove only the directory mktemp made, and only if it still looks like it.
    case "${WORK:-}" in
        */creekdb_pgbench.??????) [ -d "$WORK" ] && find "$WORK" -depth -delete ;;
    esac
}

pg_start() {   # pg_start <gpu_memory_mb>
    local gpu_mb=${1:-1024}
    for f in lib/creek.so lib/libcreekdb.so.0.1 lib/age.so share/extension/creek.control share/extension/age.control; do
        [ -f "$EXT/$f" ] || { echo "missing $EXT/$f: run stage_creek.sh and build_age.sh" >&2; return 1; }
    done
    WORK=$(mktemp -d "${TMPDIR:-/tmp}/creekdb_pgbench.XXXXXX") || return 1
    DATA="$WORK/data"
    "$PGBIN/initdb" -D "$DATA" -U bench --auth=trust --no-sync -E UTF8 --locale=C >"$WORK/initdb.log" 2>&1 ||
        { cat "$WORK/initdb.log"; return 1; }
    cat >>"$DATA/postgresql.conf" <<CONF
listen_addresses = ''
unix_socket_directories = '$WORK'
port = 5432
max_connections = 60
shared_preload_libraries = 'creek,age'
dynamic_library_path = '$EXT/lib:\$libdir'
extension_control_path = '$EXT/share:\$system'
creek.database = 'postgres'
creek.engine_library = '$EXT/lib/libcreekdb.so.0.1'
creek.gpu_memory_mb = $gpu_mb
creek.host_memory_mb = 4096
creek.query_timeout_ms = ${CREEK_QUERY_TIMEOUT_MS:-60000}
timezone = 'UTC'
shared_buffers = '1GB'
work_mem = '64MB'
maintenance_work_mem = '512MB'
max_wal_size = '8GB'
fsync = off
synchronous_commit = off
full_page_writes = off
jit = off
CONF
    "$PGBIN/pg_ctl" -D "$DATA" -l "$WORK/server.log" -w -t 120 start >/dev/null ||
        { tail -40 "$WORK/server.log"; return 1; }
    PG_STARTED=1
    PSQL=("$PGBIN/psql" -X -q -h "$WORK" -p 5432 -U bench -d postgres -v ON_ERROR_STOP=1)
    export PGHOST="$WORK" PGPORT=5432 PGUSER=bench PGDATABASE=postgres
}
