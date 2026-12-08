#!/usr/bin/env python3
"""Writes LDBC as typed Parquet with the reference's own COPY TO, one file per CSV file, so both engines
load the same files with real column types (INT64, TIMESTAMP, DATE). Prints the Cypher statements.
Usage: ldbc_parquet_export.py <serialize.cypher> <out dir>   | kuzu -r <db>"""
import re, sys

serialize, out = sys.argv[1], sys.argv[2]
node_props, rel_defs = {}, {}
for line in open(serialize):
    m = re.match(r"\s*create node table (\w+) \((.*)\);", line, re.I)
    if m:
        cols = [c.strip().split()[0] for c in re.sub(r",?\s*PRIMARY KEY\(.*\)", "", m[2]).split(",")]
        node_props[m[1]] = cols
        continue
    m = re.match(r"\s*create rel table (\w+) \(FROM (\w+) TO (\w+)(.*)\);", line, re.I)
    if m:
        props = [c.strip().split()[0] for c in m[4].split(",") if c.strip() and c.strip().upper() not in ("MANY_MANY", "MANY_ONE", "ONE_MANY", "ONE_ONE")]
        rel_defs[m[1]] = (m[2], m[3], props)
        continue
    m = re.match(r'\s*copy (\w+) from "\{\}/([^"]+)\.csv"', line, re.I)
    if not m:
        continue
    name, file = m[1], m[2]
    if name in node_props:
        cols = ", ".join(f"n.{c}" for c in node_props[name])
        print(f'COPY (MATCH (n:{name}) RETURN {cols}) TO "{out}/{file}.parquet";')
    else:
        a, b, props = rel_defs[name]
        cols = ", ".join(["a.ID", "b.ID"] + [f"r.{p}" for p in props])
        print(f'COPY (MATCH (a:{a})-[r:{name}]->(b:{b}) RETURN {cols}) TO "{out}/{file}.parquet";')
