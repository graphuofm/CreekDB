#!/usr/bin/env bash
# Builds the external baselines under bench_data/temporal/build (never in git, never in their repos):
# SNAP's temporal motif counter with timers, the TGL sampler extension. Run once.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../../../scripts/ref_corpus.sh"
ROOT=${TB_DATA:-$CREEKDB_BENCH_DATA/temporal}
S=$ROOT/build/snap-cpp
if [ ! -x "$ROOT/build/tm_timed" ]; then
  (cd "$S/examples/temporalmotifs" && make -j8 > /dev/null)
  O=$S/examples/temporalmotifs
  g++ -std=c++98 -O3 -DNDEBUG -fopenmp -I"$S/snap-core" -I"$S/snap-adv" -I"$S/glib-core" -I"$O" \
    -o "$ROOT/build/tm_timed" "$HERE/tm_timed.cpp" "$S/snap-adv/temporalmotifs.cpp" "$S/snap-core/Snap.o" -lrt -lgomp -w
fi
if [ ! -f "$ROOT/build/tgl_sampler/ok" ]; then
  PY=$ROOT/envs/tbench-py/bin/python
  mkdir -p "$ROOT/build/tgl_sampler"
  (cd "$ROOT/build/tgl_sampler" && g++ -O3 -fopenmp -shared -std=c++14 -fPIC $($PY -m pybind11 --includes) \
    "$ROOT/build/tgl/sampler_core.cpp" -o sampler_core$($PY -c 'import sysconfig;print(sysconfig.get_config_var("EXT_SUFFIX"))') && touch ok)
fi
ls -la "$ROOT/build/tm_timed" "$ROOT/build/tgl_sampler"
