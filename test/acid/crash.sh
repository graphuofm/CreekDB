#!/usr/bin/env bash
# Durability of one writer: runs acid_check, kills it with SIGKILL after a random time, starts it again on the
# same directory (it checks that it finds the last acknowledged unit, or the one in flight, whole), and so on.
#   test/acid/crash.sh <seed> <kills> [acid_check options...]
set -u
ROOT=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
BIN=${ACID_BIN:-$ROOT/build/release/test/acid}
WORK=$(mktemp -d "${TMPDIR:-/tmp}/creekdb_acid_crash.XXXXXX")
seed=$1; kills=$2; shift 2
RANDOM=$seed
for k in $(seq 1 "$kills"); do
    "$BIN/acid_check" --dir "$WORK/db" --ack-file "$WORK/ack" --seed "$seed" --units 1000000 --reopen-every 0 "$@" \
        > "$WORK/out.$k" 2>&1 &
    pid=$!
    sleep "$(awk -v r=$RANDOM 'BEGIN{printf "%.3f", 0.3 + (r % 2500) / 1000}')"
    if ! kill -9 $pid 2>/dev/null; then
        wait $pid
        echo "seed $seed FAILED: run $k ended by itself, see $WORK/out.$k"
        exit 1
    fi
    wait $pid 2>/dev/null
done
last=$(tail -1 "$WORK/ack" 2>/dev/null || echo 0)
if ! timeout 1800 "$BIN/acid_check" --dir "$WORK/db" --ack-file "$WORK/ack" --seed "$seed" --units $((last + 40)) \
    --reopen-every 0 "$@" > "$WORK/out.final" 2>&1; then
    echo "seed $seed FAILED after the last kill, see $WORK/out.final"
    exit 1
fi
echo "seed $seed ok: $kills kills, $(head -1 "$WORK/out.final")"
