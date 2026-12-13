# Sourced by the creek_pg tests that run pg/try.sh: the PostgreSQL bin directory to give it.
#   creek_test_pgbin <PostgreSQL bin dir> <build dir> <the test's own mktemp -d directory>
# A conda-built PostgreSQL before 18 cannot run from a private layout (try.sh), so creek's extension
# files would have to go into the env itself, which may be shared. Instead such a server is cloned into
# the test's directory (conda create --clone --offline: from the package cache, a few seconds) and the
# files go into the clone. Any other server is used as it is.
creek_test_pgbin() {
    local pgbin=$1 build=$2 tmp=$3 major env
    major=$("$pgbin/postgres" --version | sed -n 's/^postgres (PostgreSQL) \([0-9][0-9]*\).*/\1/p')
    env=$(cd "$pgbin/.." && pwd -P)
    if [ "$major" -ge 18 ] || [ ! -d "$env/conda-meta" ]; then
        echo "$pgbin"
        return
    fi
    # CONDA_REGISTER_ENVS=false: no line in ~/.conda/environments.txt for an env that is gone after the test.
    CONDA_REGISTER_ENVS=false "${CREEKDB_CONDA_ROOT:-$HOME/miniforge3}/bin/conda" create -q -y --offline --clone "$env" -p "$tmp/pg" \
        >"$tmp/clone.log" 2>&1 || { cat "$tmp/clone.log" >&2; return 1; }
    cp --remove-destination "$build"/pg/share/extension/creek.control "$build"/pg/share/extension/creek--*.sql "$tmp/pg/share/extension/"
    echo "$tmp/pg/bin"
}
