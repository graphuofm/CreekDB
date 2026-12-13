#!/usr/bin/env bash
# try.sh in a build directory that has creek.so for its main PostgreSQL only (pg/lib), no pg/<major>/lib:
# a build without CREEKDB_PG_CONFIGS_EXTRA (the README's "Try it"). try.sh once exited there without a
# word (an `ls` of the missing pg/<major> under pipefail). Runs the cookbook on a copy of the build's
# layout with only pg/lib and pg/share (links), in a mktemp -d directory.
#   creek_pg_try_layout_test.sh <PostgreSQL bin dir of the main version> <build dir>
set -u
PGBIN=${1:-$HOME/miniforge3/envs/creekdb-pg/bin}
BUILD=$(cd "${2:?build directory}" && pwd)
HERE=$(cd "$(dirname "$0")" && pwd)
if [ ! -x "$PGBIN/postgres" ]; then
    echo "SKIP: no PostgreSQL server in $PGBIN"
    exit 77
fi
TMP=$(mktemp -d "${TMPDIR:-/tmp}/creek_pgtest.XXXXXX") || exit 1
trap 'case $TMP in */creek_pgtest.??????) find "$TMP" -depth -delete ;; esac' EXIT
mkdir -p "$TMP/build/pg"
ln -s "$BUILD/pg/lib" "$TMP/build/pg/lib"
ln -s "$BUILD/pg/share" "$TMP/build/pg/share"
ln -s "$(readlink -f "$BUILD/libcreekdb.so")" "$TMP/build/libcreekdb.so"
TMPDIR=$TMP bash "$HERE/creek_pg_cookbook_test.sh" "$PGBIN" "$TMP/build"
