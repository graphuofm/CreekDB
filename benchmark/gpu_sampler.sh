#!/usr/bin/env bash
# Samples GPU and CPU load while a benchmark runs: one line per interval, for the report's "GPU load
# during each measurement". Stops when the file <out>.stop appears or after an hour without one.
#   benchmark/gpu_sampler.sh <out.tsv> [interval seconds, default 5]
out=$1
interval=${2:-5}
echo -e "time\tgpu_util\tgpu_mem_mib\tgpu_procs\tload1\tprocesses(pid:name:mib:sm%)" >> "$out"
while [ ! -e "$out.stop" ]; do
    util=$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits | tr -d ' ' | tr ',' '\t')
    procs=$(nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader,nounits |
        awk -F', ' '{n=$2; sub(".*/","",n); gsub(" ","_",n); printf "%s:%s:%s ", $1, n, $3}')
    pm=$(nvidia-smi pmon -c 1 -s u 2>/dev/null | awk '!/^#/ && $2 != "-" {printf "%s:%s ", $2, $4}')
    n=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
    echo -e "$(date +%H:%M:%S)\t$util\t$n\t$(cut -d' ' -f1 /proc/loadavg)\t$procs| sm% $pm" >> "$out"
    sleep "$interval"
done
rm -f "$out.stop"
