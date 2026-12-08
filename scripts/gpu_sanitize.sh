#!/usr/bin/env bash
# TS-G01: runs every GPU test binary under compute-sanitizer's memcheck (with leak check),
# racecheck, initcheck and synccheck and reports every error.
#
#   scripts/gpu_sanitize.sh [--tools memcheck,racecheck,initcheck,synccheck] [--build DIR]
#                           [--out DIR] [--filter REGEX] [--gtest-filter PATTERN]
#                           [--timeout SECONDS] [--jobs N] [--force-jit] [--summarize]
#
#   --out           where logs and summary go (default <build>/sanitize)
#   --filter        only binaries whose path matches REGEX (e.g. 'graph|temporal')
#   --gtest-filter  passed to each binary (default: all tests)
#   --timeout       per binary and tool (default 3600; racecheck is slow)
#   --jobs          binaries sanitized at the same time (default 2; the GPU is shared)
#   --force-jit     compile every expression shape at first use (CREEKDB_FORCE_JIT): with the default
#                   threshold, tests never reach the fused NVRTC kernels. The tool sees those kernels
#                   (reports read "at creekdb_fused+0x...", no source line).
#   --summarize     do not run anything; rebuild summary.tsv from the logs already in --out
#
# Binaries: every executable under <build>/test/*/ (the e2e runner and concurrency tests too when
# built with -DCREEKDB_ENGINE_TESTS=ON).
# Output: <out>/<tool>/<binary>.log (+ .stdout, .rc), and <out>/summary.tsv with
#   binary  tool  errors  cache_leaks  status  seconds  log
# errors: reports of the tool, except leaks of process-lifetime caches (cuDF's default pinned
# host pool, kvikio bounce buffers, nvCOMP temp space, our TransferEngine's staging buffers and the
# pinned pool behind HostBuffer, capped at 4 GiB), which are counted in cache_leaks.
# A sweep with all four tools also runs scripts/check_device_calls.sh over libcreekdb.so (tool devicecalls,
# status clean or errors): device code nvcc can miscompile, which no sanitizer sees until a kernel fails.
# racecheck: errors = the "errors" of its RACECHECK SUMMARY (hazards of severity error).
# status: clean / errors / failed (the tests themselves failed under the tool) / timeout / no-gpu
# (the binary makes no CUDA call) / incomplete (--summarize: the run did not finish).
# Exit status is non-zero when any run is not clean. The issue ledger is not written (the normal
# ctest run already records the same tests).
set -uo pipefail
ROOT=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
ENV=${CREEKDB_CONDA_ROOT:-$HOME/miniforge3}/envs/creekdb
export PATH=$ENV/bin:$PATH
BUILD=$ROOT/build/release
ALL_TOOLS=memcheck,racecheck,initcheck,synccheck
TOOLS=$ALL_TOOLS
FILTER=
GTEST=
TIMEOUT=3600
JOBS=2
OUT=
SUMMARIZE=0
while [ $# -gt 0 ]; do
    case $1 in
    --tools) TOOLS=$2; shift ;;
    --build) BUILD=$2; shift ;;
    --out) OUT=$2; shift ;;
    --filter) FILTER=$2; shift ;;
    --gtest-filter) GTEST=$2; shift ;;
    --timeout) TIMEOUT=$2; shift ;;
    --jobs) JOBS=$2; shift ;;
    --force-jit) export CREEKDB_FORCE_JIT=1 ;;
    --summarize) SUMMARIZE=1 ;;
    *) sed -n '2,33p' "$0"; exit 2 ;;
    esac
    shift
done
SAN=$(command -v compute-sanitizer) || { echo "compute-sanitizer not found"; exit 2; }
OUT=${OUT:-$BUILD/sanitize}
mkdir -p "$OUT"
unset CREEKDB_ISSUE_LEDGER
BENIGN='make_default_pinned_mr|BounceBufferPool|nvcompBatched[A-Za-z]*GetTempSize|TransferEngine::TransferEngine|HostBuffer::HostBuffer'

# classify <log> <tool> <rc>: prints "errors cache_leaks status".
classify() {
    local log=$1 tool=$2 rc=$3 errors cache status
    # Reports block by block; leaks allocated by library-lifetime caches count as cache_leaks.
    read -r errors cache < <(awk -v benign="$BENIGN" '
        function flush() { if (blk != "") { if (blk ~ /^Leaked/ && txt ~ benign) c++; else e++ } blk = ""; txt = "" }
        /^========= [A-Z]/ {
            flush()
            line = substr($0, 11)
            if (line ~ /^(COMPUTE-SANITIZER|ERROR SUMMARY|LEAK SUMMARY|RACECHECK SUMMARY)/) next
            blk = line; txt = line; next
        }
        blk != "" { txt = txt "\n" $0 }
        END { flush(); print e + 0, c + 0 }' "$log" 2>/dev/null)
    if [ "$tool" = racecheck ]; then
        local r
        r=$(sed -nE 's/.*RACECHECK SUMMARY: .*\(([0-9]+) errors?.*/\1/p' "$log" 2>/dev/null | tail -1)
        [ -n "$r" ] && errors=$r
    fi
    # Exit code 99 is the tool's own "errors were reported", already counted above.
    if grep -q "terminated before first instrumented API call" "$log" 2>/dev/null; then
        status=no-gpu
        errors=0
    elif [ "$rc" = 124 ]; then
        status=timeout
    elif [ "$rc" = unknown ]; then
        status=incomplete
    elif [ "${errors:-0}" != "0" ]; then
        status=errors
    elif [ "$rc" != 0 ] && [ "$rc" != 99 ]; then
        status=failed
    else
        status=clean
    fi
    echo "${errors:-0} ${cache:-0} $status"
}

run_one() {
    local bin=$1 tool=$2
    local name
    name=$(basename "$bin")
    mkdir -p "$OUT/$tool"
    local log=$OUT/$tool/$name.log
    local args=(--tool "$tool" --error-exitcode 99 --log-file "$log" --print-limit 5000 --launch-timeout 0)
    case $tool in
    memcheck) args+=(--leak-check full) ;;
    racecheck) args+=(--racecheck-report all) ;;
    esac
    local gargs=(--gtest_brief=1)
    [ -n "$GTEST" ] && gargs+=("--gtest_filter=$GTEST")
    local start end rc
    start=$(date +%s)
    timeout "$TIMEOUT" "$SAN" "${args[@]}" "$bin" "${gargs[@]}" > "$log.stdout" 2>&1
    rc=$?
    end=$(date +%s)
    echo "$rc $((end - start))" > "$log.rc"
    read -r errors cache status < <(classify "$log" "$tool" "$rc")
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$name" "$tool" "$errors" "$cache" "$status" "$((end - start))" "$log"
}
export -f run_one classify
export OUT TIMEOUT GTEST SAN BENIGN

if [ $SUMMARIZE = 1 ]; then
    for log in "$OUT"/*/*.log; do
        [ -e "$log" ] || continue
        tool=$(basename "$(dirname "$log")")
        name=$(basename "$log" .log)
        rc=unknown
        secs=?
        [ -f "$log.rc" ] && read -r rc secs < "$log.rc"
        if [ "$rc" = unknown ] && grep -qE "(ERROR|RACECHECK) SUMMARY" "$log"; then
            # Finished before .rc files existed: the gtest output tells whether tests failed.
            rc=0
            grep -q "FAILED" "$log.stdout" 2>/dev/null && rc=1
        fi
        read -r errors cache status < <(classify "$log" "$tool" "$rc")
        printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$name" "$tool" "$errors" "$cache" "$status" "$secs" "$log"
    done > "$OUT/runs.tsv"
else
    mapfile -t BINARIES < <(find "$BUILD/test" -mindepth 2 -maxdepth 2 -type f -executable -not -name '*.so' | sort)
    if [ -n "$FILTER" ]; then
        mapfile -t BINARIES < <(printf '%s\n' "${BINARIES[@]}" | grep -E -- "$FILTER")
    fi
    [ ${#BINARIES[@]} -gt 0 ] || { echo "no test binaries under $BUILD/test"; exit 2; }
    IFS=',' read -ra TL <<< "$TOOLS"
    {
        for t in "${TL[@]}"; do
            for b in "${BINARIES[@]}"; do
                printf '%s\t%s\n' "$b" "$t"
            done
        done
    } | xargs -P "$JOBS" -L 1 bash -c 'run_one "$0" "$1"' > "$OUT/runs.tsv"
    if [ "$TOOLS" = "$ALL_TOOLS" ] && [ -f "$BUILD/libcreekdb.so" ]; then
        start=$(date +%s)
        mkdir -p "$OUT/devicecalls"
        "$ROOT/scripts/check_device_calls.sh" "$BUILD/libcreekdb.so" > "$OUT/devicecalls/libcreekdb.log" 2>&1
        rc=$?
        count=$(wc -l < "$OUT/devicecalls/libcreekdb.log")
        printf 'libcreekdb.so\tdevicecalls\t%s\t0\t%s\t%s\t%s\n' "$count" "$([ $rc = 0 ] && echo clean || echo errors)" \
            "$(($(date +%s) - start))" "$OUT/devicecalls/libcreekdb.log" >> "$OUT/runs.tsv"
    fi
fi

{
    printf 'binary\ttool\terrors\tcache_leaks\tstatus\tseconds\tlog\n'
    sort "$OUT/runs.tsv"
} > "$OUT/summary.tsv"
column -t -s $'\t' "$OUT/summary.tsv" | cut -c1-120
echo
bad=$(awk -F'\t' 'NR > 1 && $5 != "clean" && $5 != "no-gpu"' "$OUT/summary.tsv" | wc -l)
echo "$(($(wc -l < "$OUT/summary.tsv") - 1)) runs, $bad not clean; logs in $OUT"
for f in $(awk -F'\t' 'NR > 1 && $5 == "errors" { print $7 }' "$OUT/summary.tsv"); do
    echo "--- $f (first errors)"
    grep -m 6 -E '^========= (Invalid|Race|Uninitialized|Barrier|Leaked|Program hit|Error)' "$f"
done
[ "$bad" = 0 ]
