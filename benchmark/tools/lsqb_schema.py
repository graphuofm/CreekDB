#!/usr/bin/env python3
"""Writes schema.cypher and copy.cypher for an LSQB projected-fk directory.
Usage: lsqb_schema.py <dataset dir> <ladybug/benchmark/lsqb/schema.cypher>"""
import os, re, sys

out, schema = sys.argv[1], sys.argv[2]
text = open(schema).read()
statements = [s.strip() for s in text.split(";") if s.strip()]
tables = []
lines = []
for s in statements:
    s = re.sub(r"\s+", " ", s)
    lines.append(s + ";")
    m = re.match(r"(?i)create (node|rel) table (\w+)", s)
    if m:
        tables.append((m.group(1).lower(), m.group(2)))
with open(os.path.join(out, "schema.cypher"), "w") as f:
    f.write("\n".join(lines) + "\n")
files = {n[:-4].lower(): n for n in os.listdir(out) if n.endswith(".csv")}
with open(os.path.join(out, "copy.cypher"), "w") as f:
    for order in ("node", "rel"):
        for kind, name in tables:
            if kind == order:
                file = files[name.lower()]
                f.write('COPY %s FROM "${DATASET_DIR}/%s" (HEADER=true, DELIM="|");\n' % (name, file))
