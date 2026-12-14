#!/usr/bin/env bash
# install.sh twice into one server: first a conda-tarball tree (libcreekdb, libcreekdb_cuvs.so, --rapids),
# then a self-contained one (lib/self-contained, no plug-in). The second install must leave no plug-in of
# the first behind (the engine would load it: shared RAPIDS libraries and a second libstdc++ in the
# server) and no rapids link. No PostgreSQL or GPU: a stand-in server layout (a `postgres` that prints its
# version, plpgsql files) and stand-in libraries, all in a mktemp -d directory.
#   creek_install_upgrade_test.sh
set -u
HERE=$(cd "$(dirname "$0")/.." && pwd)
TMP=$(mktemp -d "${TMPDIR:-/tmp}/creek_pgtest.XXXXXX") || exit 1
trap 'case $TMP in */creek_pgtest.??????) find "$TMP" -depth -delete ;; esac' EXIT
fail() { echo "FAIL: $*"; exit 1; }

# The server: bin/postgres, lib/plpgsql.so, share/extension/plpgsql.control (creek_pg_dirs' "lib:share").
mkdir -p "$TMP/server/bin" "$TMP/server/lib" "$TMP/server/share/extension" "$TMP/rapids"
printf '#!/bin/sh\necho "postgres (PostgreSQL) 18.1"\n' >"$TMP/server/bin/postgres"
chmod +x "$TMP/server/bin/postgres"
touch "$TMP/server/lib/plpgsql.so" "$TMP/server/share/extension/plpgsql.control" "$TMP/rapids/libcudf.so"

# A release tree: $1 its directory, then the plug-ins it holds.
tree() {
    local t=$1 f
    shift
    mkdir -p "$t/lib" "$t/pg/18/lib" "$t/pg/share/extension"
    cp "$HERE/install.sh" "$HERE/creek_env.sh" "$t/"
    echo engine >"$t/lib/libcreekdb.so.0.1.0"
    ln -s libcreekdb.so.0.1.0 "$t/lib/libcreekdb.so.0.1"
    ln -s libcreekdb.so.0.1 "$t/lib/libcreekdb.so"
    for f in "$@"; do echo plugin >"$t/lib/$f"; done
    echo creek >"$t/pg/18/lib/creek.so"
    touch "$t/pg/share/extension/creek.control" "$t/pg/share/extension/creek--0.1.sql"
}
tree "$TMP/conda" libcreekdb_cuvs.so
tree "$TMP/static"
echo "self-contained" >"$TMP/static/lib/self-contained"
ENGINE=$TMP/server/lib/creekdb

env -u CONDA_PREFIX bash "$TMP/conda/install.sh" --pg-bin "$TMP/server/bin" --rapids "$TMP/rapids" >"$TMP/1.log" 2>&1 ||
    { cat "$TMP/1.log"; fail "install of the conda tree"; }
[ -f "$ENGINE/libcreekdb_cuvs.so" ] || fail "the conda tree's plug-in was not installed"
[ -L "$ENGINE/rapids" ] || fail "no rapids link after the conda tree"

env -u CONDA_PREFIX bash "$TMP/static/install.sh" --pg-bin "$TMP/server/bin" >"$TMP/2.log" 2>&1 ||
    { cat "$TMP/2.log"; fail "install of the self-contained tree"; }
[ ! -e "$ENGINE/libcreekdb_cuvs.so" ] || fail "libcreekdb_cuvs.so of the conda tree is still in $ENGINE"
[ ! -e "$ENGINE/rapids" ] && [ ! -L "$ENGINE/rapids" ] || fail "the rapids link is still in $ENGINE"
[ -e "$ENGINE/libcreekdb.so" ] || fail "no engine after the second install"
grep -q "LD_LIBRARY_PATH" "$TMP/2.log" && fail "the self-contained install asks for LD_LIBRARY_PATH"
echo "install upgrade: conda tree then self-contained tree, no plug-in or rapids link left"
