#!/usr/bin/env bash
# Phase 2 of the temporal benchmarks (BM-20..22, BM-T01..T09): run only when the lead says the GPU is reserved.
#   scripts/tbench_final.sh [rows...]     default: every row, in the order below
# Results: benchmark/results/<date>-sm86-final/temporal/. Decisions and limits of each row: progress.txt there.
#
# The GPU is shared with another user's jobs and --gpu-memory is not a hard limit (the bench agent saw its peak go over by more
# than 2 GB), so before each row:
#   limit = free GPU memory - GPU_MARGIN_MIB - GPU_OVERSHOOT_MIB; below the row's minimum it waits up to WAIT_MINUTES, then skips.
#   host memory available must cover the row's need, or it waits and skips the same way.
# During a row a guard kills the row's whole process group if free GPU memory falls under GUARD_GPU_FREE_MIB or available host
# memory under GUARD_HOST_MIB. Skipped and killed rows are written to progress.txt and the report; nothing is retried.
# DRY_RUN=1 prints the decisions and runs nothing.
set -u
ROOT=$(git rev-parse --show-toplevel)
source "$ROOT/scripts/ref_corpus.sh"
DATA=$CREEKDB_BENCH_DATA/temporal
OUT=${OUT:-$ROOT/benchmark/results/$(date +%Y%m%d)-sm86-final/temporal}
TB=$ROOT/build/release/benchmark/temporal/tbench
BUDGET=${BUDGET:-60}
ROWS=${*:-bm20 bm21 bm22 t01 t02 t03 t05 t06 t07 t08 t09}
GPU_MARGIN_MIB=${GPU_MARGIN_MIB:-3072}       # our real peak stays this far under what is free
GPU_OVERSHOOT_MIB=${GPU_OVERSHOOT_MIB:-3072} # what the real peak may pass the limit by
GPU_LIMIT_MAX_MIB=${GPU_LIMIT_MAX_MIB:-14336}
GUARD_GPU_FREE_MIB=${GUARD_GPU_FREE_MIB:-2048}
GUARD_HOST_MIB=${GUARD_HOST_MIB:-3072}
WAIT_MINUTES=${WAIT_MINUTES:-15}
DISK_FREE_MIN_GB=${DISK_FREE_MIN_GB:-26}     # 20 GB stay free for the others, 6 GB for what a row adds
DRY_RUN=${DRY_RUN:-0}
mkdir -p "$OUT" "$DATA/logs"
ulimit -c 0

# Row needs: smallest GPU limit (MiB) worth running with, and host memory to have available (MiB).
min_gpu_mib() {
  case "$1" in
    bm20|t06) echo 4096 ;;
    t03|t07) echo 8192 ;;
    *) echo 6144 ;;
  esac
}
host_need_mib() {
  case "$1" in
    bm20|t06) echo 8192 ;;
    t02|t09) echo 16384 ;;
    bm22|t07) echo 24576 ;;
    bm21|t01|t08) echo 32768 ;;
    t03|t05) echo 40960 ;;
    *) echo 16384 ;;
  esac
}

gpu_free_mib() {
  nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits | awk -F', *' '{print $1 - $2}'
}
host_avail_mib() { awk '/^MemAvailable:/ {print int($2 / 1024)}' /proc/meminfo; }
disk_free_gb() { df --output=avail -BG "$DATA" | tail -1 | tr -dc 0-9; }
others() { nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader | tr '\n' ';'; }
say() { echo "$*" | tee -a "$OUT/progress.txt"; }

# Waits until the row's needs are met: 0 and LIMIT_MIB set, or 1 after WAIT_MINUTES.
LIMIT_MIB=0
wait_for_room() {
  local row=$1 need_gpu need_host free avail waited=0
  need_gpu=$(min_gpu_mib "$row")
  need_host=$(host_need_mib "$row")
  while :; do
    free=$(gpu_free_mib)
    avail=$(host_avail_mib)
    LIMIT_MIB=$((free - GPU_MARGIN_MIB - GPU_OVERSHOOT_MIB))
    [ "$LIMIT_MIB" -gt "$GPU_LIMIT_MAX_MIB" ] && LIMIT_MIB=$GPU_LIMIT_MAX_MIB
    if [ "$LIMIT_MIB" -ge "$need_gpu" ] && [ "$avail" -ge "$need_host" ]; then
      say "== $row room: GPU free $free MiB -> limit $LIMIT_MIB MiB (minimum $need_gpu); host available $avail MiB (need $need_host); waited $waited min"
      return 0
    fi
    if [ "$waited" -ge "$WAIT_MINUTES" ] || [ "$DRY_RUN" = 1 ]; then
      say "== $row SKIPPED: GPU free $free MiB -> limit $LIMIT_MIB MiB (minimum $need_gpu); host available $avail MiB (need $need_host); waited $waited min; on the GPU: $(others)"
      return 1
    fi
    sleep 60
    waited=$((waited + 1))
  done
}

# Runs a command in its own process group under the guard. Sets GUARD_NOTE.
GUARD_NOTE=
run_guarded() {
  local log=$1 pid free avail min_free=999999 min_host=999999 killed=0
  shift
  GUARD_NOTE=
  setsid "$@" > "$log" 2>&1 &
  pid=$!
  while kill -0 "$pid" 2> /dev/null; do
    free=$(gpu_free_mib)
    avail=$(host_avail_mib)
    [ "$free" -lt "$min_free" ] && min_free=$free
    [ "$avail" -lt "$min_host" ] && min_host=$avail
    if [ "$killed" = 0 ] && { [ "$free" -lt "$GUARD_GPU_FREE_MIB" ] || [ "$avail" -lt "$GUARD_HOST_MIB" ]; }; then
      killed=1
      GUARD_NOTE="KILLED by the guard: GPU free $free MiB (floor $GUARD_GPU_FREE_MIB), host available $avail MiB (floor $GUARD_HOST_MIB); on the GPU: $(others)"
      kill -TERM -- "-$pid" 2> /dev/null
      sleep 10
      kill -KILL -- "-$pid" 2> /dev/null
    fi
    sleep 2
  done
  wait "$pid"
  local rc=$?
  GUARD_NOTE="rc=$rc lowest GPU free $min_free MiB, lowest host available $min_host MiB${GUARD_NOTE:+; $GUARD_NOTE}"
  return "$rc"
}

{
  echo "code: $(git -C "$ROOT" rev-parse --short HEAD)$(git -C "$ROOT" status --porcelain | grep -qv '^??' && echo ' (with local changes)')"
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
  lscpu | sed -n 's/^Model name: *//p'; nproc
  grep -E '^(MemTotal|MemAvailable)' /proc/meminfo
  echo "budget per cell: $BUDGET s; GPU margin $GPU_MARGIN_MIB MiB, assumed overshoot $GPU_OVERSHOOT_MIB MiB, guard floors GPU $GUARD_GPU_FREE_MIB MiB, host $GUARD_HOST_MIB MiB"
  uptime
} > "$OUT/environment.txt"

for r in $ROWS; do
  if [ "$(disk_free_gb)" -lt "$DISK_FREE_MIN_GB" ]; then
    say "== $r SKIPPED: only $(disk_free_gb) GB free on the filesystem"
    continue
  fi
  wait_for_room "$r" || continue
  limit_bytes=$((LIMIT_MIB * 1024 * 1024))
  extra=()
  if [ "$r" = bm22 ]; then
    # cuGraph runs in its own process while ours holds its graph: the limit is shared.
    limit_bytes=$((limit_bytes / 2))
    extra=(--external-gpu-memory "$limit_bytes")
  fi
  say "== $r start $(date) limit $((limit_bytes >> 20)) MiB; GPU $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader); load $(cut -d' ' -f1-3 /proc/loadavg); on the GPU: $(others)"
  [ "$DRY_RUN" = 1 ] && continue
  run_guarded "$DATA/logs/final-$r.log" "$TB" --phase final --out "$OUT" --gpu-memory "$limit_bytes" --budget "$BUDGET" "${extra[@]}" "$r"
  say "== $r end $(date) $GUARD_NOTE"
  if [ "$r" = t03 ]; then
    # Gradoop on the file the row measured, all logical CPUs (local Flink, no GPU); answers checked by check.py.
    D=$DATA/citibike/full
    grep -q citibike_full "$OUT/t03.tsv" 2> /dev/null || D=$DATA/citibike/data
    avail=$(host_avail_mib)
    if [ "$avail" -lt 40960 ]; then
      say "== gradoop SKIPPED: host available $avail MiB (need 40960)"
    else
      export XMX_MB=32768 MANAGED_MB=20480 NETWORK_MB=2048 STATIONS=$D/station.csv
      say "== gradoop start $(date) on $D, load $(cut -d' ' -f1-3 /proc/loadavg)"
      run_guarded "$OUT/gradoop_citibike.txt" timeout 14400 "$ROOT/benchmark/temporal/ext/gradoop/run.sh" "$D/trip.csv" 32 csv 3
      say "== gradoop end $(date) $GUARD_NOTE"
      python3 -I "$ROOT/benchmark/temporal/ext/gradoop/check.py" "$D/station.csv" "$D/trip.csv" > "$OUT/gradoop_citibike_check.txt" 2>&1
    fi
  fi
done
[ "$DRY_RUN" = 1 ] || python3 "$ROOT/benchmark/temporal/py/report.py" "$OUT"
