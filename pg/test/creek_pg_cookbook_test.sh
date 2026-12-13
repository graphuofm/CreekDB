#!/usr/bin/env bash
# Runs pg/cookbook.sql through pg/try.sh: every statement must return at least one row and none may
# fail. Checks the try-out script and the examples that README.md and AGENTS.md point to.
#   creek_pg_cookbook_test.sh <PostgreSQL bin dir> <build dir>
set -u
PGBIN=${1:-$HOME/miniforge3/envs/creekdb-pg/bin}
BUILD=${2:?build directory}
HERE=$(cd "$(dirname "$0")" && pwd)
if [ ! -x "$PGBIN/postgres" ]; then
    echo "SKIP: no PostgreSQL server in $PGBIN (conda env creekdb-pg)"
    exit 77
fi
TMP=$(mktemp -d "${TMPDIR:-/tmp}/creek_pgtest.XXXXXX") || exit 1
trap 'case $TMP in */creek_pgtest.??????) find "$TMP" -depth -delete ;; esac' EXIT
. "$HERE/creek_pg_server.sh"
PGBIN=$(creek_test_pgbin "$PGBIN" "$BUILD" "$TMP") || { echo "FAIL: cannot clone the PostgreSQL env"; exit 1; }
OUT=$(PGBIN=$PGBIN TMPDIR=$TMP "$HERE/../try.sh" "$BUILD" <"$HERE/../cookbook.sql" 2>&1)
STATEMENTS=$(grep -c '^SELECT ' "$HERE/../cookbook.sql")
RESULTS=$(printf '%s\n' "$OUT" | grep -cE '^\([0-9]+ rows?\)$')
fail() { echo "FAIL: $1"; printf '%s\n' "$OUT" | tail -n 60; exit 1; }
printf '%s\n' "$OUT" | grep -q 'ERROR' && fail "a statement failed"
printf '%s\n' "$OUT" | grep -q '^(0 rows)$' && fail "a statement returned no rows"
[ "$STATEMENTS" -gt 0 ] && [ "$RESULTS" = "$STATEMENTS" ] || fail "$RESULTS results for $STATEMENTS statements"
echo "cookbook: $RESULTS statements, all with rows"
