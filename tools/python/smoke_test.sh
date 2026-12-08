#!/usr/bin/env bash
# AP-18: installs a built package into a clean env and runs smoke_test.py there. Nothing is uploaded.
#   smoke_test.sh wheel              env creekdb-pip: pip, RAPIDS' wheels, dist/creekdb-*.whl
#   smoke_test.sh conda              env creekdb-conda: conda, conda/out, with cuDF and cuGraph
#   smoke_test.sh --existing wheel   only run it; exit 77 (ctest: skipped) unless that env passed here before
# The envs are large, and can go: conda env remove -n creekdb-pip.
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
CONDA=${CREEKDB_CONDA_ROOT:-$HOME/miniforge3}/bin
EXISTING=0
if [ "${1:-}" = --existing ]; then
    EXISTING=1
    shift
fi
KIND=${1:?wheel or conda}
case $KIND in
wheel) NAME=creekdb-pip ;;
conda) NAME=creekdb-conda ;;
*) echo "wheel or conda" >&2; exit 2 ;;
esac
ENV=${CREEKDB_CONDA_ROOT:-$HOME/miniforge3}/envs/$NAME
# Written once the env is complete and has passed: an env still being installed is not a failure.
READY=$ENV/creekdb-smoke-ready
if [ "$EXISTING" = 1 ]; then
    if [ ! -f "$READY" ]; then
        echo "skipped: env $NAME is not ready (tools/python/smoke_test.sh $KIND)"
        exit 77
    fi
else
    set -e
    rm -f "$READY"
    if [ "$KIND" = wheel ]; then
        WHEEL=$(ls -t "$ROOT"/dist/creekdb-*.whl | head -1)
        [ -x "$ENV/bin/python" ] || "$CONDA/mamba" create -y -q -n "$NAME" -c conda-forge python=3.12 pip
        # With its dependencies first, then again in case this version was there already. Twice in all:
        # alone, to show the engine needs nothing else, then with cuDF and cuGraph.
        "$ENV/bin/pip" install --no-cache-dir -q "$WHEEL"
        "$ENV/bin/pip" install --no-cache-dir -q --force-reinstall --no-deps "$WHEEL"
        (cd / && env -u PYTHONPATH -u LD_LIBRARY_PATH "$ENV/bin/python" -I "$ROOT/tools/python/smoke_test.py")
        "$ENV/bin/pip" install --no-cache-dir -q "$WHEEL[frames,rapids]"
    else
        rm -rf "$ENV"
        "$CONDA/mamba" create -y -q -n "$NAME" --override-channels -c "file://$ROOT/conda/out" -c rapidsai -c conda-forge -c nvidia \
            python=3.12 creekdb cudf=26.10 cugraph=26.10
    fi
    set +e
fi
SCRATCH=$(mktemp -d)
trap 'rm -rf "$SCRATCH"' EXIT
cp "$ROOT/tools/python/smoke_test.py" "$SCRATCH/"
cd "$SCRATCH"
# A clean process: no PYTHONPATH, no build directory on any path, no libraries from the outside.
env -u PYTHONPATH -u LD_LIBRARY_PATH -u CONDA_PREFIX "$ENV/bin/python" -I smoke_test.py
status=$?
if [ "$status" = 0 ] && [ "$EXISTING" = 0 ]; then
    touch "$READY"
fi
exit "$status"
