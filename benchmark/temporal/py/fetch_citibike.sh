#!/usr/bin/env bash
# Downloads the CitiBike trip bundles of 2017 and 2018 (BM-T03, the window of Gradoop's CBA program) into $1.
cd "$1" || exit 1
for y in 2017 2018; do
  curl -sS -fL --max-time 1500 -o "$y-citibike-tripdata.zip" "https://s3.amazonaws.com/tripdata/$y-citibike-tripdata.zip" || echo "FAIL $y"
done
echo finished
du -sh .
