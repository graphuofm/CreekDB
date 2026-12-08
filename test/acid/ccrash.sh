#!/usr/bin/env bash
# Durability and atomicity of concurrent writers: runs acid_concurrent, kills it with SIGKILL after a random time,
# checks the database it left (balances sum, balances match the Log, acknowledged transfers present), goes on.
#   test/acid/ccrash.sh <seed> <kills> [threads]
set -u
ROOT=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
BIN=${ACID_BIN:-$ROOT/build/release/test/acid}
WORK=$(mktemp -d "${TMPDIR:-/tmp}/creekdb_acid_ccrash.XXXXXX")
seed=$1; kills=$2; threads=${3:-6}
RANDOM=$seed
for k in $(seq 1 "$kills"); do
    "$BIN/acid_concurrent" --dir "$WORK/db" --ack-dir "$WORK/ack" --seed $((seed * 100 + k)) --threads "$threads" \
        --readers 1 --seconds 600 > "$WORK/out.$k" 2>&1 &
    pid=$!
    sleep "$(awk -v r=$RANDOM 'BEGIN{printf "%.3f", 1.0 + (r % 3000) / 1000}')"
    if ! kill -9 $pid 2>/dev/null; then
        wait $pid
        echo "seed $seed FAILED: run $k ended by itself, see $WORK/out.$k"
        exit 1
    fi
    wait $pid 2>/dev/null
    if grep -qE 'VIOLATION|unexpected' "$WORK/out.$k"; then
        echo "seed $seed FAILED before kill $k, see $WORK/out.$k"
        exit 1
    fi
    if ! timeout 600 "$BIN/acid_concurrent" --dir "$WORK/db" --ack-dir "$WORK/ack" --check > "$WORK/check.$k" 2>&1; then
        echo "seed $seed FAILED after kill $k, see $WORK/check.$k"
        exit 1
    fi
done
echo "seed $seed ok: $kills kills; $(tail -1 "$WORK/check.$kills")"
