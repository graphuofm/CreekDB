#!/usr/bin/env python3
"""LDBC SNB SF1 with time for BM-T01 / BM-T02 / BM-T08.

Input: LadybugDB's dataset/ldbc-1/csv (no deletion dates: this export of the LDBC generator only has
creation dates). Output: <out>/*.csv with the columns the benchmark queries use, and two schemas.
The creation date is the start of validity. Deletion times are SYNTHETIC: per table a fixed fraction
of rows gets end = start + exponential(mean 400 days), from a seeded generator, the rest stay open
(NULL end). Timestamps are written as 'YYYY-MM-DD HH:MM:SS.mmm'.

  prep_ldbc.py <ldbc csv dir> <out dir>
"""
import csv, math, os, random, sys
from datetime import datetime, timedelta

src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
FMT_IN = "%Y-%m-%dT%H:%M:%S.%f%z"


def ts(s):
    return s[:10] + " " + s[11:23]


def add_days(s, days):
    d = datetime.strptime(s, "%Y-%m-%d %H:%M:%S.%f") + timedelta(days=days)
    return d.strftime("%Y-%m-%d %H:%M:%S.") + f"{d.microsecond // 1000:03d}"


def table(name, infile, cols, start=None, pdel=0.0, rename=None, ts_cols=()):
    """cols: indexes to keep. start: index of the creation column (then vf, vt are appended)."""
    rng = random.Random(hash_name(name))
    n = 0
    with open(os.path.join(src, infile)) as f, open(os.path.join(out, name + ".csv"), "w") as g:
        r = f.readline().rstrip("\n").split("|")
        head = [r[i] for i in cols]
        if rename:
            head = rename
        if start is not None:
            head += ["vf", "vt"]
        g.write("|".join(head) + "\n")
        for line in f:
            r = line.rstrip("\n").split("|")
            row = []
            for i in cols:
                row.append(ts(r[i]) if i in ts_cols else r[i])
            if start is not None:
                vf = ts(r[start])
                vt = ""
                if rng.random() < pdel:
                    vt = add_days(vf, -math.log(1 - rng.random()) * 400 + 0.001)
                row += [vf, vt]
            g.write("|".join(row) + "\n")
            n += 1
    print(name, n, flush=True)


def hash_name(s):
    h = 1469598103934665603
    for c in s.encode():
        h = ((h ^ c) * 1099511628211) & ((1 << 64) - 1)
    return h ^ 42


# Node tables: drop long strings (content, image file, IP, browser), which no query reads.
table("Person", "person_0_0.csv", [0, 1, 2, 3, 4], start=5, pdel=0.05)
table("Forum", "forum_0_0.csv", [0, 1], start=2, pdel=0.05)
table("Post", "post_0_0.csv", [0, 2, 5, 7], start=2, pdel=0.10, ts_cols=(2,))
table("Comment", "comment_0_0.csv", [0, 1, 5], start=1, pdel=0.10, ts_cols=(1,))
table("Place", "place_0_0.csv", [0, 1, 3])
table("Tag", "tag_0_0.csv", [0, 1])
# Rel tables with a date.
table("knows", "person_knows_person_0_0.csv", [0, 1], start=2, pdel=0.30, rename=["from", "to"])
table("hasMember", "forum_hasMember_person_0_0.csv", [0, 1], start=2, pdel=0.20, rename=["from", "to"])
table("likePost", "person_likes_post_0_0.csv", [0, 1], start=2, pdel=0.15, rename=["from", "to"])
table("likeComment", "person_likes_comment_0_0.csv", [0, 1], start=2, pdel=0.15, rename=["from", "to"])
# Plain rel tables: visible when their two end nodes are.
for name, f in [("postHasCreator", "post_hasCreator_person_0_0.csv"), ("commentHasCreator", "comment_hasCreator_person_0_0.csv"),
                ("personIsLocatedIn", "person_isLocatedIn_place_0_0.csv"), ("hasInterest", "person_hasInterest_tag_0_0.csv"),
                ("replyOfPost", "comment_replyOf_post_0_0.csv"), ("containerOf", "forum_containerOf_post_0_0.csv"),
                ("hasModerator", "forum_hasModerator_person_0_0.csv")]:
    table(name, f, [0, 1], rename=["from", "to"])

NODE = {
    "Person": "ID INT64, firstName STRING, lastName STRING, gender STRING, birthday DATE",
    "Forum": "ID INT64, title STRING",
    "Post": "ID INT64, creationDate TIMESTAMP, language STRING, length INT64",
    "Comment": "ID INT64, creationDate TIMESTAMP, length INT64",
}
PLAIN = {"Place": "ID INT64, name STRING, type STRING", "Tag": "ID INT64, name STRING"}
RELS_T = [("knows", "Person", "Person"), ("hasMember", "Forum", "Person"), ("likePost", "Person", "Post"), ("likeComment", "Person", "Comment")]
RELS = [("postHasCreator", "Post", "Person"), ("commentHasCreator", "Comment", "Person"), ("personIsLocatedIn", "Person", "Place"),
        ("hasInterest", "Person", "Tag"), ("replyOfPost", "Comment", "Post"), ("containerOf", "Forum", "Post"), ("hasModerator", "Forum", "Person")]


def schema(ours):
    s = []
    for k, c in NODE.items():
        s.append(f"CREATE NODE TABLE {k}({c}, vf TIMESTAMP, vt TIMESTAMP, PRIMARY KEY(ID)" + (", VALID TIME (vf, vt)" if ours else "") + ");")
    for k, c in PLAIN.items():
        s.append(f"CREATE NODE TABLE {k}({c}, PRIMARY KEY(ID));")
    for r, a, b in RELS_T:
        s.append(f"CREATE REL TABLE {r}(FROM {a} TO {b}, vf TIMESTAMP, vt TIMESTAMP" + (", VALID TIME (vf, vt)" if ours else "") + ");")
    for r, a, b in RELS:
        s.append(f"CREATE REL TABLE {r}(FROM {a} TO {b});")
    return s


copy = []
for k in list(NODE) + list(PLAIN) + [r[0] for r in RELS_T] + [r[0] for r in RELS]:
    copy.append(f"COPY {k} FROM '{out}/{k}.csv' (HEADER=true, DELIM='|');")
open(os.path.join(out, "schema_ours.cypher"), "w").write("\n".join(schema(True)) + "\n")
open(os.path.join(out, "schema_ref.cypher"), "w").write("\n".join(schema(False)) + "\n")
open(os.path.join(out, "copy.cypher"), "w").write("\n".join(copy) + "\n")
