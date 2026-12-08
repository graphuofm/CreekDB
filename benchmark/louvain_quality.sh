#!/usr/bin/env bash
# BM-07: Louvain's partition depends on the implementation, so results are not compared row by row.
# Both systems write their partition of the same graph; one formula scores both (tools/modularity.py).
#   benchmark/louvain_quality.sh <dataset under bench_data> <out dir> <gpu memory bytes>
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
source "$ROOT/scripts/ref_corpus.sh"
DATA=$CREEKDB_BENCH_DATA
dataset=$1 out=$2 gpu=$3
work=$DATA/work/louvain_$dataset
rm -rf "$work"
mkdir -p "$work" "$out"
script="$work/ours.cypher"
{
    sed "s#\${DATASET_DIR}#$DATA/$dataset#g" "$DATA/$dataset/schema.cypher" "$DATA/$dataset/copy.cypher"
    echo "CALL PROJECT_GRAPH('G', ['account'], ['follows']);"
    echo "COPY (CALL louvain('G') RETURN node.ID AS id, louvain_id) TO '$work/ours.csv' (HEADER=true);"
} > "$script"
"$ROOT/build/release/tools/shell/creekdb" --gpu-memory "$gpu" --no-timer -f "$script" "$work/ours_db" > "$work/ours.log" 2>&1
refdb=$(grep -l "$DATA/$dataset/edges.csv" "$DATA"/cache/ref_*/load.md | head -1 | xargs dirname)/db
history=$(mktemp -d)
{
    echo "CALL PROJECT_GRAPH('G', ['account'], ['follows']);"
    echo "COPY (CALL louvain('G') RETURN node.ID AS id, louvain_id) TO '$work/ref.csv' (HEADER=true);"
} | "$CREEKDB_KUZU_SHELL" -m csv -b -p "$history" "$refdb" > "$work/ref.log" 2>&1
rm -rf "$history"
{
    printf 'ours: '; python3 "$ROOT/benchmark/tools/modularity.py" "$DATA/$dataset/edges.csv" "$work/ours.csv" 2>&1 | tail -1
    printf 'reference: '; python3 "$ROOT/benchmark/tools/modularity.py" "$DATA/$dataset/edges.csv" "$work/ref.csv" 2>&1 | tail -1
} > "$out/louvain_quality.txt"
cat "$out/louvain_quality.txt"
rm -rf "$work"
