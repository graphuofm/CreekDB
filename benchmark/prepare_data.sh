#!/usr/bin/env bash
# Downloads and converts the benchmark data that is not in ladybug/dataset. Data never goes into git.
# Idempotent: a dataset whose directory has its DONE file is left alone. Sources and steps are the
# record of what was run; see the DATASET.txt written next to each dataset.
#   benchmark/prepare_data.sh [lj|amazon|sift|fiqa|lsqb|ldbc-sf10|ldbc-parquet|all]
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../scripts/ref_corpus.sh"
DATA=$CREEKDB_BENCH_DATA
LADYBUG=$CREEKDB_LADYBUG_ROOT
PY="python3 -I"
mkdir -p "$DATA/dl"
what=${1:-all}
want() { [ "$what" = all ] || [ "$what" = "$1" ]; }
# The disk is shared: a download or conversion must leave more than 40 GB free on the filesystem. Raw
# downloads are deleted once they are converted.
room() { # GB needed
    local free
    free=$(df --output=avail -BG "$DATA" | tail -1 | tr -dc 0-9)
    if [ "$free" -lt $((40 + $1)) ]; then
        echo "not enough disk: $free GB free, this step needs $1 GB and 40 GB must stay free" >&2
        exit 3
    fi
}
stamp() { # dir text
    printf '%s\nprepared %s by benchmark/prepare_data.sh\n' "$2" "$(date -u +%FT%TZ)" > "$1/DATASET.txt"
    touch "$1/DONE"
}

# SNAP graphs as account(ID) and follows(FROM, TO, weight). The weight is a deterministic function of
# the edge, 1..100, because SNAP has none and BM-05 asks for weighted shortest paths.
snap() { # name source (text, '#' comments, tab separated)
    local name=$1 src=$2 dir=$DATA/$1
    [ -f "$dir/DONE" ] && return 0
    mkdir -p "$dir"
    grep -v '^#' "$src" | tr -d '\r' | awk -F'\t' -v OFS=',' '{print $1, $2, (($1*2654435 + $2*40503) % 100) + 1}' > "$dir/edges.csv"
    awk -F',' '{print $1; print $2}' "$dir/edges.csv" | sort -n -u -S 4G --parallel=8 -T "$DATA/dl" > "$dir/nodes.csv"
    cat > "$dir/schema.cypher" <<SCHEMA
CREATE NODE TABLE account(ID INT64 PRIMARY KEY);
CREATE REL TABLE follows(FROM account TO account, weight INT64);
SCHEMA
    cat > "$dir/copy.cypher" <<COPY
COPY account FROM "\${DATASET_DIR}/nodes.csv";
COPY follows FROM "\${DATASET_DIR}/edges.csv";
COPY
    stamp "$dir" "$name: $(wc -l < "$dir/nodes.csv") vertices, $(wc -l < "$dir/edges.csv") edges; weight = ((src*2654435 + dst*40503) % 100) + 1"
}

if want lj; then
    if [ ! -f "$DATA/lj/DONE" ]; then
        room 3
        src=$DATA/dl/snap-lj/soc-LiveJournal1.txt
        [ -f "$src.gz" ] || { mkdir -p "$DATA/dl/snap-lj"; curl -sS -L -o "$src.gz" https://snap.stanford.edu/data/soc-LiveJournal1.txt.gz; }
        gunzip -c "$src.gz" > "$src"
        snap lj "$src"
        rm -f "$src" "$src.gz"
    fi
fi

if want amazon; then
    if [ ! -f "$DATA/amazon/DONE" ]; then
        cp "$LADYBUG/dataset/snap/amazon0601/csv/amazon-edges.csv" "$DATA/dl/amazon.txt"
        snap amazon "$DATA/dl/amazon.txt"
        rm -f "$DATA/dl/amazon.txt"
    fi
fi

if want sift; then
    if [ ! -f "$DATA/sift/DONE" ]; then
        room 2
        mkdir -p "$DATA/dl/sift" "$DATA/sift"
        [ -f "$DATA/dl/sift/sift.tar.gz" ] || curl -sS -o "$DATA/dl/sift/sift.tar.gz" ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz
        tar -xzf "$DATA/dl/sift/sift.tar.gz" -C "$DATA/dl/sift"
        $PY "$HERE/tools/fvecs_to_npy.py" "$DATA/dl/sift/sift" "$DATA/sift"
        rm -rf "$DATA/dl/sift"
        stamp "$DATA/sift" "SIFT1M (corpus-texmex.irisa.fr): base 1M x 128, query 10k, ground truth top-100 (L2)"
    fi
fi

if want fiqa; then
    if [ ! -f "$DATA/fiqa/DONE" ]; then
        room 1
        mkdir -p "$DATA/dl/fiqa" "$DATA/fiqa"
        [ -f "$DATA/dl/fiqa/fiqa.zip" ] || curl -sS -L -o "$DATA/dl/fiqa/fiqa.zip" https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/fiqa.zip
        unzip -q -o "$DATA/dl/fiqa/fiqa.zip" -d "$DATA/dl/fiqa"
        $PY "$HERE/tools/beir_to_csv.py" "$DATA/dl/fiqa/fiqa" "$DATA/fiqa"
        rm -rf "$DATA/dl/fiqa"
        stamp "$DATA/fiqa" "BEIR FiQA-2018 (financial QA corpus): corpus.jsonl to docs.csv, queries.jsonl to questions.csv"
    fi
fi

if want lsqb; then
    if [ ! -f "$DATA/lsqb-sf1/DONE" ]; then
        room 2
        mkdir -p "$DATA/dl/lsqb" "$DATA/lsqb-sf1"
        a=$DATA/dl/lsqb/social-network-sf1-projected-fk.tar.zst
        [ -f "$a" ] || curl -sS -L -o "$a" https://datasets.ldbcouncil.org/lsqb/social-network-sf1-projected-fk.tar.zst
        tar -I zstd -xf "$a" -C "$DATA/dl/lsqb"
        mv "$DATA"/dl/lsqb/social-network-sf1-projected-fk/* "$DATA/lsqb-sf1/"
        rm -rf "$DATA/dl/lsqb"
        $PY "$HERE/tools/lsqb_schema.py" "$DATA/lsqb-sf1" "$LADYBUG/benchmark/lsqb/schema.cypher"
        stamp "$DATA/lsqb-sf1" "LSQB SF1, projected-fk layout (datasets.ldbcouncil.org/lsqb), schema from ladybug/benchmark/lsqb/schema.cypher"
    fi
fi

if want ldbc-sf10; then
    if [ ! -f "$DATA/ldbc-sf10/DONE" ]; then
        # 2.6 GB download, 9 GB of CSV; the update streams and checksums are not extracted.
        room 12
        mkdir -p "$DATA/dl/sf10" "$DATA/ldbc-sf10/csv"
        a=$DATA/dl/sf10/sf10.tar.zst
        [ -f "$a" ] || curl -sS -L -o "$a" https://datasets.ldbcouncil.org/snb-interactive-v1/social_network-sf10-CsvComposite-StringDateFormatter.tar.zst
        tar -I zstd -xf "$a" --strip-components=2 -C "$DATA/ldbc-sf10/csv" --wildcards '*/dynamic/[a-z]*_0_0.csv' '*/static/[a-z]*_0_0.csv'
        rm -rf "$DATA/dl/sf10"
        # This generator also writes language and email on person; the benchmark schema has no such columns.
        cut -d'|' -f1-8 "$DATA/ldbc-sf10/csv/person_0_0.csv" > "$DATA/ldbc-sf10/csv/person.tmp"
        mv "$DATA/ldbc-sf10/csv/person.tmp" "$DATA/ldbc-sf10/csv/person_0_0.csv"
        stamp "$DATA/ldbc-sf10" "LDBC SNB Interactive v1 SF10, CsvComposite-StringDateFormatter (datasets.ldbcouncil.org/snb-interactive-v1), initial snapshot only"
    fi
fi

if want ldbc-parquet; then
    if [ ! -f "$DATA/ldbc-sf1-parquet/DONE" ]; then
        room 1
        # The reference database of the benchmarks' LDBC schema (made by the first bench run on it).
        REFDB=$(grep -l 'knows' "$DATA"/cache/ref_*/load.md | while read -r f; do grep -q bi15 "$f" || dirname "$f"; done | head -1)/db
        mkdir -p "$DATA/ldbc-sf1-parquet"
        history=$(mktemp -d)
        python3 -I "$HERE/tools/ldbc_parquet_export.py" "$LADYBUG/benchmark/serialize.cypher" "$DATA/ldbc-sf1-parquet" |
            "$CREEKDB_KUZU_SHELL" -r -m csv -b -p "$history" "$REFDB" > "$DATA/ldbc-sf1-parquet/export.log" 2>&1
        rm -rf "$history"
        stamp "$DATA/ldbc-sf1-parquet" "LDBC SNB SF1 written by the reference's COPY TO from its copy of ladybug/dataset/ldbc-1: typed Parquet, one file per CSV file"
    fi
fi
