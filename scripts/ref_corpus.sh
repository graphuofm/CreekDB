# Sourced by scripts that use data from outside the repository (bash). Sets, unless already set:
#   CREEKDB_REF_CORPUS    directory with kuzu-ref/, ladybug/ and bench_data/: the first of the directory
#                      above this checkout and the one above that (worktrees in <dir>/wt/<branch>)
#                      that holds one of them (the same rule as CMakeLists.txt)
#   CREEKDB_KUZU_SHELL    <corpus>/kuzu-ref/build/tools/shell/kuzu (the reference shell)
#   CREEKDB_LADYBUG_ROOT  <corpus>/ladybug
#   CREEKDB_BENCH_DATA    <corpus>/bench_data (BENCH_DATA, the older name, still wins)
#   CREEKDB_CONDA_ROOT    the conda installation holding the envs creekdb, creekdb-py, ...: $HOME/miniforge3
# and CREEKDB_DEFAULT_LEDGER, the main checkout's issues/ledger.jsonl (empty without one).
creekdbCheckout=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
if [ -z "${CREEKDB_REF_CORPUS:-}" ]; then
    CREEKDB_REF_CORPUS=$(cd "$creekdbCheckout/.." && pwd)
    for creekdbCandidate in "$creekdbCheckout/.." "$creekdbCheckout/../.."; do
        if [ -e "$creekdbCandidate/ladybug" ] || [ -e "$creekdbCandidate/kuzu-ref" ] || [ -e "$creekdbCandidate/bench_data" ]; then
            CREEKDB_REF_CORPUS=$(cd "$creekdbCandidate" && pwd)
            break
        fi
    done
fi
export CREEKDB_REF_CORPUS
CREEKDB_KUZU_SHELL=${CREEKDB_KUZU_SHELL:-$CREEKDB_REF_CORPUS/kuzu-ref/build/tools/shell/kuzu}
CREEKDB_LADYBUG_ROOT=${CREEKDB_LADYBUG_ROOT:-$CREEKDB_REF_CORPUS/ladybug}
CREEKDB_BENCH_DATA=${BENCH_DATA:-${CREEKDB_BENCH_DATA:-$CREEKDB_REF_CORPUS/bench_data}}
CREEKDB_CONDA_ROOT=${CREEKDB_CONDA_ROOT:-$HOME/miniforge3}
CREEKDB_DEFAULT_LEDGER=
if creekdbCommon=$(git -C "$creekdbCheckout" rev-parse --path-format=absolute --git-common-dir 2>/dev/null) &&
    [ -d "$(dirname "$creekdbCommon")/issues" ]; then
    CREEKDB_DEFAULT_LEDGER=$(dirname "$creekdbCommon")/issues/ledger.jsonl
fi
unset creekdbCandidate creekdbCommon
