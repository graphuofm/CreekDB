#!/usr/bin/env bash
set -euo pipefail
# The GPU code targets sm_70 to sm_90 plus PTX, the project's default; libraries come from $PREFIX.
export CMAKE_BUILD_PARALLEL_LEVEL=${CPU_COUNT:-8}
export SKBUILD_CMAKE_ARGS="-GNinja;-DCMAKE_PREFIX_PATH=$PREFIX;-DCMAKE_CUDA_COMPILER=$BUILD_PREFIX/bin/nvcc;\
-DCMAKE_CUDA_HOST_COMPILER=$CXX;-DPython_EXECUTABLE=$PYTHON;-DCREEKDB_PACKAGE_KIND=conda;\
-DCMAKE_SHARED_LINKER_FLAGS=-L$PREFIX/lib;-DCMAKE_MODULE_LINKER_FLAGS=-L$PREFIX/lib"
"$PYTHON" -m pip install . -vv --no-deps --no-build-isolation
