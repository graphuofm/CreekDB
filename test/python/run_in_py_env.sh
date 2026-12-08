#!/usr/bin/env bash
# Runs a Python test module with the conda env creekdb-py and the binding built against it
# (CREEKDB_ENV=creekdb-py scripts/build.sh creekdb_python). Exit 77, which ctest reports as skipped, when
# either is absent: a build with env creekdb alone does not have them.
#   run_in_py_env.sh <repo root> <unittest module...>
set -uo pipefail
ROOT=$1
shift
ENV=${CREEKDB_CONDA_ROOT:-$HOME/miniforge3}/envs/creekdb-py
PACKAGE_DIR=$ROOT/build/creekdb-py/tools/python
if [ ! -x "$ENV/bin/python" ]; then
    echo "skipped: conda env creekdb-py is not installed (tools/python/README.md)"
    exit 77
fi
if ! ls "$PACKAGE_DIR"/creekdb/_creekdb.*.so >/dev/null 2>&1; then
    echo "skipped: no binding in $PACKAGE_DIR; run CREEKDB_ENV=creekdb-py scripts/build.sh creekdb_python"
    exit 77
fi
cd "$ROOT/test/python"
# As `conda activate` would: CuPy, which cuDF calls for some operations, finds the CUDA headers there.
exec env PYTHONPATH="$PACKAGE_DIR" CONDA_PREFIX="$ENV" "$ENV/bin/python" -B -m unittest -v "$@"
