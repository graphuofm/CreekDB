#!/usr/bin/env python3
"""Answers of the Gradoop driver by plain counting, sharing no code with it. Run with python3 -I.
  check.py station.csv trip.csv
Timestamps are compared as text: 'YYYY-MM-DD HH:MM:SS' sorts in time order, so no time zone or epoch is involved."""
import csv
import sys

T1, T2 = "2017-07-01 08:30:00", "2018-07-01 08:30:00"
key = {}
with open(sys.argv[1], newline="") as f:
    for r in csv.DictReader(f):
        key[r["id"]] = (r["name"], r["cellId"])
n = snap = only1 = only2 = both = dur = unknown = inverted = 0
groups = set()
with open(sys.argv[2]) as f:
    next(f)
    for line in f:
        a, b, vf, vt, _, d = line.rstrip("\n").split(",")
        n += 1
        dur += int(d)
        inverted += vt < vf
        one, two = vf <= T1 < vt, vf <= T2 < vt
        snap += one
        only1 += one and not two
        only2 += two and not one
        both += one and two
        if a in key and b in key:
            groups.add((key[a], key[b], vf[5:7]))
        else:
            unknown += 1
print(f"CHECK trips={n} unknown_station_trips={unknown} vt_before_vf={inverted}")
print(f"CHECK snapshot edges={snap}")
print(f"CHECK diff _diff[-1]={only1},_diff[0]={both},_diff[1]={only2}")
print(f"CHECK grouping super_edges={len(groups)},sum_count={n - unknown},avg_dur={dur / n if n else float('nan'):.4f}")
