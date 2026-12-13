#!/usr/bin/env bash
# Installs the release artifacts of scripts/make_release.sh the way docs/install.md says, into a NEW
# conda env that has only run-time packages (no compilers, nothing of the creekdb build envs), and runs
# the cookbook through the tarball's try.sh: all statements must return rows, none may fail.
#
#   scripts/test_release_install.sh [--wheel] [--fresh] [--keep] <artifact dir>
#
#   --wheel   also install the creekdb wheel into a new Python 3.12 env (pip, RAPIDS' wheels from PyPI
#             and pypi.nvidia.com) and run a query, PageRank and the JIT from Python
#   --fresh   download every conda package again (a private package cache) instead of using the
#             shared one; proves the channels alone are enough
#   --keep    keep the temporary directory (env, unpacked tarball) and print its path
#
# Downloads public packages from conda-forge, rapidsai (and PyPI, pypi.nvidia.com with --wheel); sends
# nothing else anywhere. The PostgreSQL server listens on a unix socket in a temporary directory only.
# Uses the GPU with CREEK_GPU_MB (default 1024) MiB.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
WHEEL=0 FRESH=0 KEEP=0
while [ $# -gt 1 ]; do
    case $1 in
    --wheel) WHEEL=1 ;;
    --fresh) FRESH=1 ;;
    --keep) KEEP=1 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
    esac
    shift
done
ART=$(cd "${1:?usage: scripts/test_release_install.sh [--wheel] [--fresh] [--keep] <artifact dir>}" && pwd)
CONDA=${CREEKDB_CONDA_ROOT:-$HOME/miniforge3}/bin/conda
(cd "$ART" && sha256sum -c --quiet SHA256SUMS)
TARBALL=$(ls "$ART"/creek-*-linux-x86_64.tar.gz)
NAME=$(basename "$TARBALL" .tar.gz)

T=$(mktemp -d "${TMPDIR:-/tmp}/creek_install.XXXXXX")
cleanup() {
    if [ "$KEEP" = 1 ]; then
        echo "kept: $T"
    else
        case $T in */creek_install.??????) find "$T" -depth -delete ;; esac
    fi
}
trap cleanup EXIT
[ "$FRESH" = 1 ] && export CONDA_PKGS_DIRS=$T/pkgs

# A shell with nothing of this machine's build setup: no conda env on PATH, no LD_LIBRARY_PATH.
clean() { env -i HOME="$HOME" USER="${USER:-}" LANG=C.UTF-8 TMPDIR="$T" PATH="$1:/usr/bin:/bin" "${@:2}"; }

echo "== unpack $NAME.tar.gz"
tar -C "$T" -xzf "$TARBALL"
echo "== conda env create -f environment.yml (into $T/env)"
SECONDS=0
"$CONDA" env create -q -y -p "$T/env" -f "$T/$NAME/environment.yml" >"$T/env_create.log" 2>&1 ||
    { tail -n 30 "$T/env_create.log"; exit 1; }
echo "   ${SECONDS} s, $(du -sh "$T/env" | cut -f1)"
"$CONDA" list -p "$T/env" >"$T/env_packages.txt"
# No C or C++ compiler. nvcc can come with RAPIDS' dependencies (it did through libcugraph -> libraft-headers ->
# ucxx -> cuda-core -> cuda-bindings -> cuda-nvcc-impl, before libcugraph left the env), but without a host
# compiler it compiles nothing.
for tool in gcc g++ cc c++ x86_64-conda-linux-gnu-gcc x86_64-conda-linux-gnu-g++ clang cmake make ninja; do
    [ ! -e "$T/env/bin/$tool" ] || { echo "FAIL: the run-time env has $tool"; exit 1; }
done
[ ! -e "$T/env/bin/nvcc" ] || echo "   note: nvcc came with RAPIDS' dependencies; no host compiler"

echo "== ./try.sh < cookbook.sql"
STATEMENTS=$(grep -c '^SELECT ' "$T/$NAME/cookbook.sql")
OUT=$(cd "$T/$NAME" && clean "$T/env/bin" CREEK_GPU_MB="${CREEK_GPU_MB:-1024}" ./try.sh <cookbook.sql 2>&1) || true
printf '%s\n' "$OUT" >"$T/cookbook.out"
RESULTS=$(printf '%s\n' "$OUT" | grep -cE '^\([0-9]+ rows?\)$' || true)
fail() { echo "FAIL: $1"; printf '%s\n' "$OUT" | tail -n 60; exit 1; }
printf '%s\n' "$OUT" | grep -q 'ERROR' && fail "a statement failed"
printf '%s\n' "$OUT" | grep -q '^(0 rows)$' && fail "a statement returned no rows"
[ "$STATEMENTS" -gt 0 ] && [ "$RESULTS" = "$STATEMENTS" ] || fail "$RESULTS results for $STATEMENTS statements"
echo "   cookbook: $RESULTS statements, all with rows"

if [ "$WHEEL" = 1 ]; then
    WHL=$(ls "$ART"/creekdb-[0-9]*.whl)
    echo "== pip install $(basename "$WHL") (new Python 3.12 env)"
    SECONDS=0
    "$CONDA" create -q -y -p "$T/py" -c conda-forge --override-channels python=3.12 pip >"$T/py_create.log" 2>&1 ||
        { tail -n 30 "$T/py_create.log"; exit 1; }
    clean "$T/py/bin" pip install -q --no-cache-dir --extra-index-url=https://pypi.nvidia.com "$WHL" >"$T/pip.log" 2>&1 ||
        { tail -n 30 "$T/pip.log"; exit 1; }
    echo "   ${SECONDS} s, $(du -sh "$T/py" | cut -f1)"
    cat >"$T/wheel_test.py" <<'PY'
import creekdb
db = creekdb.Database(gpu_memory_limit=1 << 30)
conn = creekdb.Connection(db)
assert conn.execute("RETURN 1 + 1 AS two").get_all() == [[2]]   # docs/install.md
conn.execute("CREATE NODE TABLE P(id INT64 PRIMARY KEY, age INT64)")
conn.execute("CREATE REL TABLE K(FROM P TO P)")
for i in range(6):
    conn.execute("CREATE (:P {id: $i, age: $a})", {"i": i, "a": 20 + i})
for a, b in [(0, 1), (1, 2), (2, 0), (3, 4)]:
    conn.execute("MATCH (a:P {id: $a}), (b:P {id: $b}) CREATE (a)-[:K]->(b)", {"a": a, "b": b})
assert conn.execute("MATCH (a:P {id: 0})-[:K*1..2]->(b) RETURN count(DISTINCT b)").get_all() == [[2]]
assert conn.execute("MATCH (p:P) RETURN sum(p.age * 2 + 1)").get_all() == [[2 * sum(range(20, 26)) + 6]]
conn.execute("CALL PROJECT_GRAPH('G', ['P'], ['K'])")
top = conn.execute("CALL page_rank('G') RETURN node.id AS id, rank ORDER BY rank DESC LIMIT 1").get_all()
assert top[0][0] in (0, 1, 2), top
print("   wheel: creekdb", creekdb.__version__, "- 2-hop, JIT expression, PageRank ok")
PY
    (cd "$T" && clean "$T/py/bin" python -I wheel_test.py) || { echo "FAIL: the wheel"; exit 1; }
fi
echo "PASS"
