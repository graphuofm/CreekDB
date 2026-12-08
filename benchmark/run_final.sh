#!/usr/bin/env bash
# The final benchmark measurement of the general BM rows (BM-01..10, BM-30, BM-40), at SF1 and then SF10.
# Run only with the GPU reserved. Results are written under benchmark/results/<date>-sm86-final/ as they
# come; a row that stops leaves the others intact, and running this again continues (bench --resume).
#
#   benchmark/run_final.sh [out dir] [rows, default all: bm01 bm04 bm02 bm03 bm05 bm06 bm07 bm08 bm09 bm10
#       bm40 bm01sf10 bm02sf10]
#
# The machine is shared: other people's jobs and other sessions run on it, so
#   - before a row: disk stays above 40 GB free, the host has the memory the row may need, and the device
#     limit leaves our real peak at least 3 GB under what is free on the GPU. --gpu-memory is not a hard
#     device limit: the real peak has been up to 2.4 GB over it (the CUDA pool, kernels). If something is
#     short the row waits up to 15 minutes, then is skipped and written to skipped.txt.
#   - during a row: a guard stops the row (whole process group) if the GPU gets under 1 GB free or the host
#     under 4 GB available, before the OOM killer picks a process that may be someone else's. guard.txt says
#     when; the row can be run again afterwards.
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
B=$ROOT/build/release/benchmark
Q=$ROOT/benchmark/queries
source "$ROOT/scripts/ref_corpus.sh"
DATA=$CREEKDB_BENCH_DATA
OUT=${1:-$ROOT/benchmark/results/$(date +%Y%m%d)-sm86-final}
shift || true
ROWS=${*:-bm01 bm04 bm02 bm03 bm05 bm06 bm07 bm08 bm09 bm10 bm40 bm01sf10 bm02sf10}
CACHE=$DATA/cache
WORK=$DATA/work
LADYBUG=$CREEKDB_LADYBUG_ROOT
mkdir -p "$OUT" "$WORK"
export CREEKDB_ISSUE_LEDGER=${CREEKDB_ISSUE_LEDGER:-$CREEKDB_DEFAULT_LEDGER}

KEEP_FREE_GB=40        # filesystem
GPU_MARGIN_MIB=3072    # our real peak stays this far under what is free on the GPU
GPU_OVERHEAD_MIB=2460  # real peak over --gpu-memory, worst seen
GPU_MAX_MIB=10240      # one limit for all rows when there is room: results stay comparable
WAIT_SECONDS=900

log() { echo "[$(date +%H:%M:%S)] $*"; }
ran() { [ -f "$OUT/$1.done" ]; }
finish() { touch "$OUT/$1.done"; log "$1 done"; }
want() { case " $ROWS " in *" $1 "*) return 0;; *) return 1;; esac; }
gpu_free() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1; }
host_avail_gb() { awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo; }
disk_free_gb() { df --output=avail -BG "$DATA" | tail -1 | tr -dc 0-9; }

# Decides this row's device limit, or waits, or skips: room <row> <disk GB> <host GB> <least limit MiB>
GPU=0
room() {
    local row=$1 disk=$2 host=$3 least=$4 waited=0 limit why
    while true; do
        limit=$(($(gpu_free) - GPU_MARGIN_MIB - GPU_OVERHEAD_MIB))
        [ "$limit" -gt "$GPU_MAX_MIB" ] && limit=$GPU_MAX_MIB
        why=""
        [ "$(disk_free_gb)" -lt $((KEEP_FREE_GB + disk)) ] && why="$why disk $(disk_free_gb) GB free, needs $((KEEP_FREE_GB + disk));"
        [ "$(host_avail_gb)" -lt "$host" ] && why="$why host $(host_avail_gb) GB available, needs $host;"
        [ "$limit" -lt "$least" ] && why="$why GPU $(gpu_free) MiB free allows a limit of $limit MiB, needs $least;"
        if [ -z "$why" ]; then
            GPU=$((limit * 1048576))
            log "$row: GPU $(gpu_free) MiB free, limit $limit MiB; host $(host_avail_gb) GB available; disk $(disk_free_gb) GB free"
            echo "$row: limit $limit MiB, GPU $(gpu_free) MiB free, host $(host_avail_gb) GB available at $(date +%H:%M:%S)" >> "$OUT/limits.txt"
            return 0
        fi
        if [ "$waited" -ge "$WAIT_SECONDS" ]; then
            echo "$row: skipped at $(date +%H:%M:%S):$why" | tee -a "$OUT/skipped.txt"
            return 1
        fi
        log "$row: waiting:$why"
        sleep 30
        waited=$((waited + 30))
    done
}

# Runs one command of a row in its own process group, which the guard can stop as a whole.
CURRENT=$OUT/.current_group
run_guarded() {
    setsid "$@" &
    local pid=$!
    echo "$pid" > "$CURRENT"
    wait "$pid"
    local rc=$?
    : > "$CURRENT"
    return $rc
}
guard() {
    while [ ! -e "$OUT/.guard.stop" ]; do
        local group gpu host
        group=$(cat "$CURRENT" 2>/dev/null || true)
        gpu=$(gpu_free)
        host=$(host_avail_gb)
        if [ -n "$group" ] && { [ "$gpu" -lt 1024 ] || [ "$host" -lt 4 ]; }; then
            echo "$(date +%H:%M:%S): stopped group $group: GPU $gpu MiB free, host $host GB available" >> "$OUT/guard.txt"
            kill -TERM -- "-$group" 2>/dev/null
            sleep 5
            kill -KILL -- "-$group" 2>/dev/null
        fi
        sleep 2
    done
}

rm -f "$OUT/gpu_load.tsv.stop" "$OUT/.guard.stop"
"$ROOT/benchmark/gpu_sampler.sh" "$OUT/gpu_load.tsv" 5 &
SAMPLER=$!
guard &
GUARD=$!
trap 'touch "$OUT/gpu_load.tsv.stop" "$OUT/.guard.stop"; wait $SAMPLER $GUARD 2>/dev/null; rm -f "$OUT/.guard.stop" "$CURRENT"' EXIT

run_bench() { # row, subdir, bench args...
    local row=$1 sub=$2
    shift 2
    mkdir -p "$OUT/$sub"
    log "$row: bench $*"
    run_guarded "$B/bench" --gpu-memory "$GPU" --cache "$CACHE" --timeout 1800 --ours-timeout 600 --slow-ms 20000 \
        --ref-bp-mib 24576 --out "$OUT/$sub" --work-dir "$WORK/$sub" --resume "$@" 2> "$OUT/$sub/$row.log"
}
# Reference databases that later rows do not need.
drop_ref() { # text in the database's load report
    grep -l -- "$1" "$CACHE"/ref_*/load.md 2>/dev/null | while read -r f; do rm -rf "$(dirname "$f")"; done
}

if want bm01 && ! ran bm01 && room bm01 2 30 4096; then
    run_bench bm01 BM-01 "$Q/ldbc_interactive.bench" && finish bm01
fi
if want bm04 && ! ran bm04 && room bm04 1 20 4096; then
    run_bench bm04 BM-04 "$LADYBUG/benchmark/queries/ldbc-sf100" && finish bm04
fi
if want bm02 && ! ran bm02 && room bm02 2 30 4096; then
    run_bench bm02 BM-02 "$Q/ldbc_bi.bench" && finish bm02
    drop_ref bi15
fi
# q9 spills about 38 GB of intermediate rows to the host.
if want bm03 && ! ran bm03 && room bm03 2 46 4096; then
    run_bench bm03 BM-03 "$Q/lsqb.bench" && finish bm03
    drop_ref lsqb-sf1
fi
if want bm05 && ! ran bm05 && room bm05 4 35 8192; then
    run_bench bm05 BM-05/amazon "$Q/snap.bench"
    # A reference run over 15 minutes on LiveJournal counts as not answered (unverified, not counted).
    run_bench bm05 BM-05/livejournal --dataset "dir:$DATA/lj" --timeout 900 --ours-timeout 900 "$Q/snap.bench" && finish bm05
fi
if want bm06 && ! ran bm06 && room bm06 2 15 4096; then
    ok=0
    for format in csv parquet; do
        log "bm06: import $format"
        mkdir -p "$OUT/BM-06"
        run_guarded "$B/import_bench" --out "$OUT/BM-06" --work-dir "$WORK/import" --format "$format" --runs 3 --gpu-memory "$GPU" 2> "$OUT/BM-06/$format.log" || ok=1
    done
    [ "$ok" = 0 ] && finish bm06
fi
if want bm07 && ! ran bm07 && room bm07 4 30 8192; then
    for dataset in amazon lj; do
        run_bench bm07 "BM-07/$dataset" --dataset "dir:$DATA/$dataset" "$Q/algo.bench"
        log "bm07: cuGraph baseline $dataset"
        run_guarded "$B/cugraph_baseline" "$DATA/$dataset/edges.csv" "$OUT/BM-07/$dataset/cugraph.tsv" --runs 3 --gpu-memory "$GPU" 2> "$OUT/BM-07/$dataset/cugraph.log"
        run_guarded "$ROOT/benchmark/louvain_quality.sh" "$dataset" "$OUT/BM-07/$dataset" "$GPU"
    done
    finish bm07
fi
if want bm08 && ! ran bm08 && room bm08 3 25 6144; then
    log "bm08: SIFT1M"
    mkdir -p "$OUT/BM-08"
    run_guarded "$B/ann_bench" --data "$DATA/sift" --out "$OUT/BM-08" --work-dir "$WORK/ann" --gpu-memory "$GPU" --queries 1000 \
        --efs 10,20,40,80,160,320,640 2> "$OUT/BM-08/bm08.log" && finish bm08
    rm -rf "$WORK/ann"
fi
if want bm09 && ! ran bm09 && room bm09 1 15 2048; then
    run_bench bm09 BM-09 "$Q/fts.bench" && finish bm09
fi
if want bm10 && ! ran bm10 && room bm10 1 10 2048; then
    # All cores as for the other rows, and one thread: a point query need not pay for 32 threads, so the
    # reference gets its better number.
    run_bench bm10 BM-10/threads32 "$Q/point.bench"
    run_bench bm10 BM-10/threads1 --ref-threads 1 "$Q/point.bench" && finish bm10
fi
if want bm40 && ! ran bm40 && room bm40 1 15 4096; then
    log "bm40: agent replay"
    mkdir -p "$OUT/BM-40"
    python3 "$ROOT/benchmark/tools/gen_agent_log.py" "$LADYBUG/dataset/ldbc-1/csv" "$OUT/BM-40/agent.log" --requests 1000 --rate 100
    REFDB=$(grep -l 'knows' "$CACHE"/ref_*/load.md | while read -r f; do grep -q bi15 "$f" || dirname "$f"; done | head -1)/db
    run_guarded "$B/agent_bench" --dataset "$LADYBUG/dataset/ldbc-1/csv" --log "$OUT/BM-40/agent.log" --out "$OUT/BM-40" --work-dir "$WORK/agent" \
        --reference-db "$REFDB" --speeds 0.25,0.5,1,2,4,8,16 --windows 0,2,5 --reps 2 --gpu-memory "$GPU" 2> "$OUT/BM-40/bm40.log" && finish bm40
fi
if want bm01sf10 && ! ran bm01sf10 && room bm01sf10 4 35 8192; then
    run_bench bm01sf10 BM-01-SF10 --timeout 1200 "$Q/ldbc_interactive_sf10.bench" && finish bm01sf10
fi
if want bm02sf10 && ! ran bm02sf10 && room bm02sf10 4 35 8192; then
    run_bench bm02sf10 BM-02-SF10 --timeout 1200 "$Q/ldbc_bi_sf10.bench" && finish bm02sf10
fi
python3 "$ROOT/benchmark/summarize.py" "$OUT" > /dev/null
log "summary: $OUT/SUMMARY.md"
