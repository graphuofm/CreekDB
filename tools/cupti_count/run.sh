#!/usr/bin/env bash
# Runs a program with cupti_count loaded: CUDA calls of every step of benchmark/small_query.
#   tools/cupti_count/run.sh build/release/benchmark/small_query 3 0 ['extra query;']...
#   CUPTI_LOG=w tools/cupti_count/run.sh build/release/benchmark/small_query 0 1    # where each wait comes from
# Needs CUPTI: pip package nvidia-cuda-cupti, or set CUPTI_ROOT to a directory with include/ and lib/.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
ENV=${CREEKDB_CONDA_ROOT:-$HOME/miniforge3}/envs/creekdb
CUPTI_ROOT=${CUPTI_ROOT:-$HOME/.local/lib/python3.10/site-packages/nvidia/cuda_cupti}
OUT=$ROOT/build/release/libcupti_count.so
if [ ! -f "$OUT" ] || [ "$ROOT/tools/cupti_count/cupti_count.cpp" -nt "$OUT" ]; then
    "$ENV/bin/x86_64-conda-linux-gnu-g++" -std=c++20 -O1 -fPIC -shared "$ROOT/tools/cupti_count/cupti_count.cpp" \
        -I"$CUPTI_ROOT/include" -I"$ENV/targets/x86_64-linux/include" -L"$CUPTI_ROOT/lib" -l:libcupti.so.12 \
        -Wl,-rpath,"$CUPTI_ROOT/lib" -ldl -o "$OUT"
fi
LD_PRELOAD=$OUT CUDA_INJECTION64_PATH=$OUT exec "$@"
