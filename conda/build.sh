#!/usr/bin/env bash
# AP-18: builds the conda package into conda/out with conda-build, from a small env of its own
# (creekdb-condabuild). Package downloads go through the shared cache. Nothing is uploaded.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
CONDA=${CREEKDB_CONDA_ROOT:-$HOME/miniforge3}/bin
TOOL=${CREEKDB_CONDA_ROOT:-$HOME/miniforge3}/envs/creekdb-condabuild
[ -x "$TOOL/bin/conda-build" ] || "$CONDA/mamba" create -y -q -n creekdb-condabuild -c conda-forge conda-build python=3.12
export CONDA_PKGS_DIRS=${CREEKDB_CONDA_ROOT:-$HOME/miniforge3}/pkgs
export CPU_COUNT=${JOBS:-8}
"$TOOL/bin/conda-build" "$ROOT/conda/recipe" --no-anaconda-upload --override-channels \
    -c rapidsai -c conda-forge -c nvidia --output-folder "$ROOT/conda/out" --croot "$ROOT/build/conda-bld" "$@"
