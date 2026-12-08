#!/usr/bin/env bash
# Larger inputs for the final run, each in its own directory: all CitiBike years Gradoop's paper covers (2013-2020),
# tgbl-coin and tgbl-comment, sx-stackoverflow. Only curl and unzip: little CPU.
source "$(cd "$(dirname "$0")" && pwd)/../../../scripts/ref_corpus.sh"
T=$CREEKDB_BENCH_DATA/temporal
mkdir -p "$T/citibike/rawfull"
for y in 2013 2014 2015 2016 2017 2018 2019 2020; do
  curl -sS -fL --max-time 3000 -o "$T/citibike/rawfull/$y-citibike-tripdata.zip" "https://s3.amazonaws.com/tripdata/$y-citibike-tripdata.zip" || echo "FAIL citibike $y"
done
curl -sS -fL --max-time 3000 -o "$T/snap/sx-stackoverflow.txt.gz" https://snap.stanford.edu/data/sx-stackoverflow.txt.gz || echo "FAIL stackoverflow"
for n in tgbl-coin-v2 tgbl-comment; do
  mkdir -p "$T/tgb/$n"
  curl -sS -fL --max-time 3000 -o "$T/tgb/$n/d.zip" "https://object-arbutus.alliancecan.ca/swift/v1/14c95234f6cd4a21a47deafe20cce2a7/tgb/$n.zip" || echo "FAIL $n"
  (cd "$T/tgb/$n" && unzip -l d.zip | tail -8 && unzip -o -q d.zip "*edgelist*")
done
echo finished
du -sh "$T/citibike/rawfull" "$T/tgb" "$T/snap"
