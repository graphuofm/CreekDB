#!/usr/bin/env bash
# Finds kernels that nvcc 12 can miscompile: a call chain deep enough that ptxas spills its
# reconvergence tokens (BMOV.32), together with a uniform register updated in place after a call.
#
# What goes wrong (a thrust::transform over a chain of about 12 or more __noinline__ functions; see
# handoff/sanitize.md): lanes of a warp come back from the call apart, each group runs the update
# of the uniform register again, the kernel's loop counter runs away and it writes past its output
# (cudaErrorIllegalAddress, or wrong rows before that). The stack is not involved:
# cudaLimitStackSize changes nothing, the frame is known at compile time and there is no recursion.
#
#   scripts/check_device_calls.sh [--sass FILE] [BINARY...]     (default: build/release/libcreekdb.so)
#
# Prints one line per suspect kernel; the exit status is 1 if there is any. Takes minutes on
# libcreekdb.so, so it runs from scripts/gpu_sanitize.sh, not from ctest. --sass reads cuobjdump -sass
# output from a file instead (the unit test does).
set -uo pipefail
export PATH=${CREEKDB_CONDA_ROOT:-$HOME/miniforge3}/envs/creekdb/bin:$PATH

scan() {
    awk '
    function flush() {
        if (name != "" && spills > 0 && updates > 0) {
            printf "%s\t%d token spills\t%d uniform updates after a call, first: %s\n", name, spills, updates, first
            found++
        }
        name = ""; spills = 0; updates = 0; first = ""; called = 0
        split("", fresh)
    }
    /Function :/ { flush(); name = $NF; next }
    name == "" { next }
    /^[ \t]*\/\*[0-9a-f]+\*\// {
        line = $0
        sub(/^[ \t]*\/\*[0-9a-f]+\*\/[ \t]*/, "", line)
        sub(/[ \t]*;.*$/, "", line)
        sub(/^@!?U?P[0-9T][ \t]+/, "", line)
        if (line ~ /^BMOV/) { spills++; next }
        if (line ~ /^CALL/) { called = 1; split("", fresh); next }
        if (line !~ /^(U|S2UR|R2UR|VOTEU|REDUX)/ || line ~ /^ULDC/) {
            if (line ~ /^(S2UR|R2UR|VOTEU|REDUX|ULDC)[^ ]*[ \t]+UR[0-9]+/) {
                split(line, w, /[ \t,]+/); fresh[w[2]] = 1
                if (line ~ /^ULDC\.64/) { fresh["UR" (substr(w[2], 3) + 1)] = 1 }
            }
            next
        }
        split(line, w, /[ \t,]+/)
        target = w[2]
        if (target !~ /^UR[0-9]+$/) { next }
        rest = line
        sub(/^[^ \t]+[ \t]+UR[0-9]+,?/, "", rest)
        if (called && !(target in fresh) && rest ~ ("(^|[^A-Z0-9])" target "([^0-9]|$)")) {
            updates++
            if (first == "") { first = line }
        }
        fresh[target] = 1
    }
    END { flush(); exit found ? 1 : 0 }'
}

status=0
if [ "${1:-}" = --sass ]; then
    scan < "$2"
    exit $?
fi
ROOT=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
[ $# -gt 0 ] || set -- "$ROOT/build/release/libcreekdb.so"
for binary in "$@"; do
    cuobjdump -sass "$binary" | scan || status=1
done
exit $status
