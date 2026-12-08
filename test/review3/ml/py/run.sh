#!/usr/bin/env bash
# Review 3 (2026-11-10), Python probes of creekdb.ml (ML-01, ML-02, ML-03, ML-06): each script prints what the
# package does today; the lines to compare are quoted in the review report. Not registered with ctest.
#   run.sh <script.py>      python of conda env creekdb-py with the binding of this checkout
#                           (CREEKDB_ENV=creekdb-py scripts/build.sh creekdb_python); device memory capped at 1 GiB
#   fstore.py        FeatureStore: chunk boundaries, deleted rows, NULLs, the cache after writes, put_tensor(slice)
#   delta.py         FEATURE_CHUNK right after single-row autocommit writes, inside a transaction, rel tables
#   loader.py        NeighborLoader: epochs, shuffle, prefetch thread, exceptions, early exit
#   wback.py         write_back: offsets not found, duplicates, type and dimension mismatch, a failing batch
#   wback2.py        write_back inside the caller's transaction, a failure between batches, rel tables with two pairs
#   life.py          tensors after a write, after the connection and the database closed; the DLPack capsule
#   inplace.py       in-place writes through zero-copy tensors; inplace_disk.py: the same with a database file
ROOT=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
ENV=${CREEKDB_CONDA_ROOT:-$HOME/miniforge3}/envs/creekdb-py
cd "$(dirname "$0")" || exit 2
exec env PYTHONPATH="$ROOT/build/creekdb-py/tools/python" CONDA_PREFIX="$ENV" "$ENV/bin/python" -B "$@"
