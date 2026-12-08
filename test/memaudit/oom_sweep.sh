#!/usr/bin/env bash
# memaudit item 4: sweeps the injected allocation failure over every case of `memprobe oom`, one process per case
# and count mode, each on a fresh copy of the database.
#   test/memaudit/oom_sweep.sh <db made by `memprobe load`> <scratch dir> [max skip, default 400] [cases...]
set -uo pipefail
ROOT=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
PROBE=$ROOT/build/release/test/memaudit/memprobe
DB=$1
TMP=$2
MAX=${3:-400}
shift 3 2>/dev/null || shift $#
CASES=("$@")
if [ ${#CASES[@]} -eq 0 ]; then
    mapfile -t CASES < <("$PROBE" oom --db "$DB" --tmp "$TMP" --case list 2>/dev/null)
fi
mkdir -p "$TMP"
for c in "${CASES[@]}"; do
    for count in 1 all; do
        rm -rf "$TMP/oomdb"
        cp -r "$DB" "$TMP/oomdb"
        timeout 1500 "$PROBE" oom --db "$TMP/oomdb" --tmp "$TMP" --case "$c" --count "$count" --max-skip "$MAX" 2>&1 |
            tr '\r' '\n' | grep -v '^skip [0-9]*$' | grep -v 'creekdb WARN memory\|creekdb INFO' | cut -c1-700
        rc=${PIPESTATUS[0]}
        if [ "$rc" -ne 0 ] && [ "$rc" -ne 1 ]; then
            echo "case $c count=$count: PROCESS ENDED WITH STATUS $rc (124 = timeout, 134 = abort, 139 = segfault)"
        fi
    done
done
