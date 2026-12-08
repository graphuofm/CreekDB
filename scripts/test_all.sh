#!/usr/bin/env bash
# Everything the testing module checks, in one go:
#   1. build (with --engine: reconfigure with -DCREEKDB_ENGINE_TESTS=ON so the e2e runner and the
#      engine side of difftest are built; needs Database/Connection to be implemented);
#   2. ctest, tied to the master table (scripts/master_status.sh);
#   3. difftest over LadybugDB's test corpus: ours vs the reference shell with --engine, otherwise
#      the harness self-check; default directories are the S1 ones (TS-K01..03, K06, K07, K11);
#   4. with --sanitize, compute-sanitizer over all GPU tests (scripts/gpu_sanitize.sh).
#
#   scripts/test_all.sh [--engine] [--sanitize] [--timing-runs N] [difftest dirs...]
# With --engine, difftest times every passing read-only statement N warm times on both sides
# (default 3) and records gpu_slower issues in the ledger.
set -uo pipefail
ROOT=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
export PATH=${CREEKDB_CONDA_ROOT:-$HOME/miniforge3}/envs/creekdb/bin:$PATH
BUILD=$ROOT/build/release
ENGINE=0
SANITIZE=0
TIMING=3
DIRS=()
while [ $# -gt 0 ]; do
    case $1 in
    --engine) ENGINE=1 ;;
    --sanitize) SANITIZE=1 ;;
    --timing-runs) TIMING=$2; shift ;;
    -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
    *) DIRS+=("$1") ;;
    esac
    shift
done
[ ${#DIRS[@]} -gt 0 ] || DIRS=(match filter projection order_by agg arithmetic cast common cypherlogic
    explain demo_db binary_demo transfer_demo issue recursive_join shortest_path tck exceptions ddl
    comment rel_group)
status=0

echo "== build"
if [ $ENGINE = 1 ]; then
    JOBS=${JOBS:-6} "$ROOT/scripts/build.sh" >/dev/null 2>&1 # configures if needed
    cmake -DCREEKDB_ENGINE_TESTS=ON "$BUILD" >/dev/null
fi
if ! JOBS=${JOBS:-6} "$ROOT/scripts/build.sh" > "$BUILD.test_all.build.log" 2>&1; then
    echo "build failed: $(grep -E 'error|undefined reference' "$BUILD.test_all.build.log" | head -3)"
    exit 1
fi

echo "== ctest + master table"
"$ROOT/scripts/master_status.sh" --build "$BUILD" || status=1
grep -E 'tests passed|tests failed' "$BUILD/master_status/ctest.log" | tail -1

echo "== difftest"
if [ $ENGINE = 1 ]; then
    "$BUILD/tools/difftest/difftest" --mode creekdb --timing-runs "$TIMING" "${DIRS[@]}" || status=1
    "$ROOT/scripts/master_status.sh" --build "$BUILD" --no-run --difftest "$BUILD/difftest/creekdb" |
        sed -n '/TS-K rows/,$p'
else
    "$BUILD/tools/difftest/difftest" --mode selfcheck "${DIRS[@]}" || true
fi

if [ $SANITIZE = 1 ]; then
    echo "== compute-sanitizer"
    "$ROOT/scripts/gpu_sanitize.sh" --build "$BUILD" || status=1
fi
exit $status
