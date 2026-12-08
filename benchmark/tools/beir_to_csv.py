#!/usr/bin/env python3
"""A BEIR corpus to files both engines read. Usage: beir_to_csv.py <dir with corpus.jsonl, queries.jsonl> <out dir>
docs.csv: id, body (RFC 4180 quoting, newlines replaced by spaces); questions.csv: id, text;
schema.cypher and copy.cypher for both."""
import csv, json, os, re, sys

src, out = sys.argv[1], sys.argv[2]
clean = re.compile(r"[\s]+")
ndocs = 0
with open(os.path.join(src, "corpus.jsonl"), encoding="utf-8") as f, open(
    os.path.join(out, "docs.csv"), "w", encoding="utf-8", newline=""
) as o:
    w = csv.writer(o, lineterminator="\n")
    w.writerow(["id", "body"])
    for line in f:
        d = json.loads(line)
        text = clean.sub(" ", (d.get("title", "") + " " + d["text"]).strip()).replace("\\", " ")
        if not text:
            continue
        ndocs += 1
        w.writerow([ndocs, text])
nq = 0
with open(os.path.join(src, "queries.jsonl"), encoding="utf-8") as f, open(
    os.path.join(out, "questions.csv"), "w", encoding="utf-8", newline=""
) as o:
    w = csv.writer(o, lineterminator="\n")
    w.writerow(["id", "text"])
    for line in f:
        q = clean.sub(" ", json.loads(line)["text"]).strip()
        # Plain words only: quotes and backslashes in the literal would test the lexer, not search.
        q = re.sub(r"[^0-9A-Za-z ]+", " ", q)
        q = clean.sub(" ", q).strip()
        if q:
            nq += 1
            w.writerow([nq, q])
with open(os.path.join(out, "schema.cypher"), "w") as o:
    o.write("CREATE NODE TABLE doc(id INT64 PRIMARY KEY, body STRING);\n")
    o.write("CREATE NODE TABLE question(id INT64 PRIMARY KEY, text STRING);\n")
with open(os.path.join(out, "copy.cypher"), "w") as o:
    o.write('COPY doc FROM "${DATASET_DIR}/docs.csv" (HEADER=true);\n')
    o.write('COPY question FROM "${DATASET_DIR}/questions.csv" (HEADER=true);\n')
print(ndocs, "documents,", nq, "queries")
