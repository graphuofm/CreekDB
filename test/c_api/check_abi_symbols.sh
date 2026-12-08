#!/usr/bin/env bash
# See test/c_api/CMakeLists.txt.
set -euo pipefail
LIBRARY=$1 LIST=$2
export PATH="${CREEKDB_CONDA_ROOT:-$HOME/miniforge3}/envs/creekdb/bin:$PATH"
tmp=$(mktemp)
trap 'rm -f "$tmp"' EXIT
nm -D --defined-only "$LIBRARY" | awk '$2 == "T" && $3 ~ /^creekdb_/ {print $3}' | sort > "$tmp"
removed=$(comm -23 <(sort "$LIST") "$tmp")
added=$(comm -13 <(sort "$LIST") "$tmp")
if [ -n "$removed" ]; then
    echo "Removed from the C ABI, programs built against an earlier version will not load:"; echo "$removed"; exit 1
fi
if [ -n "$added" ]; then
    echo "New in the C ABI, add them to $LIST (they cannot be removed afterwards):"; echo "$added"; exit 1
fi
echo "abi symbols ok ($(wc -l < "$tmp"))"
