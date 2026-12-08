#!/usr/bin/env bash
# Runs a ctest command only when the parts of the reference corpus it needs exist (see
# test/support/ref_corpus.h); otherwise exits 77, which the test's SKIP_RETURN_CODE turns into a skip.
#   need_ref_corpus.sh [kuzu=<default path>] [ladybug=<default dir>] [bench_data=<default dir>] -- <command>...
# With $CREEKDB_REF_CORPUS set, its kuzu-ref/build/tools/shell/kuzu, ladybug and bench_data replace the
# defaults.
set -euo pipefail
while [ $# -gt 0 ] && [ "$1" != -- ]; do
    part=${1%%=*}
    path=${1#*=}
    if [ -n "${CREEKDB_REF_CORPUS:-}" ]; then
        case $part in
        kuzu) path=$CREEKDB_REF_CORPUS/kuzu-ref/build/tools/shell/kuzu ;;
        ladybug) path=$CREEKDB_REF_CORPUS/ladybug ;;
        bench_data) path=$CREEKDB_REF_CORPUS/bench_data ;;
        *) echo "need_ref_corpus.sh: unknown part $part" >&2; exit 2 ;;
        esac
    fi
    if [ ! -e "$path" ]; then
        echo "skipped: reference corpus not available: $path (set CREEKDB_REF_CORPUS)"
        exit 77
    fi
    shift
done
[ "${1:-}" = -- ] || { echo "need_ref_corpus.sh: missing -- <command>" >&2; exit 2; }
shift
exec "$@"
