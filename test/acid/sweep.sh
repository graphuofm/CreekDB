#!/usr/bin/env bash
# Many seeds of acid_check, each in a fresh directory, a few at a time.
#   test/acid/sweep.sh <first seed> <last seed> <parallel> [acid_check options...]
#   test/acid/sweep.sh 1 20 4 --units 600 --indexes
# Prints one line per seed; a failing seed's output is kept in the work directory printed at the end.
set -u
ROOT=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
BIN=${ACID_BIN:-$ROOT/build/release/test/acid}
WORK=$(mktemp -d "${TMPDIR:-/tmp}/creekdb_acid_sweep.XXXXXX")
first=$1; last=$2; par=$3; shift 3
one() {
    local seed=$1; shift
    local d="$WORK/seed$seed"
    mkdir -p "$d"
    if timeout 1800 "$BIN/acid_check" --dir "$d/db" --seed "$seed" "$@" > "$d/out" 2>&1; then
        echo "seed $seed ok"
    else
        echo "seed $seed FAILED: $(grep -A1 'ACID CHECK FAILED' "$d/out" | tail -1 | cut -c1-200) ($d/out)"
    fi
}
n=0
for seed in $(seq "$first" "$last"); do
    one "$seed" "$@" &
    n=$((n + 1))
    if [ $((n % par)) = 0 ]; then wait; fi
done
wait
echo "work directory: $WORK"
