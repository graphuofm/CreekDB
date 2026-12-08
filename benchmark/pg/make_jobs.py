#!/usr/bin/env python3
"""Writes the query jobs for pgdrv from params.json (see gen_graph.py).

    make_jobs.py <params.json> <outdir>
      -> jobs.tsv            system \t query \t params \t sql   (Q1-Q6, Q8) for `pgdrv seq`
         q7.<system>.txt     1,000 Q2 statements for `pgdrv conc`; creek passes the start as a
                             parameter (concurrent calls batch in the worker), creek_inline writes
                             it into the query text (every call runs alone)
         not_expressible.csv rows for the CSV where a system has no way to run a query

Query definitions (S = start person, T = target, [t0, t1) = time window):
  Q1 out-neighbours of S (multiset of ids; parallel edges give repeated ids)
  Q2 number of distinct persons reachable from S in 1..2 hops, S itself excluded
  Q3 the same in 1..3 hops
  Q4 friends of friends c of S (exactly 2 hops, c <> S) with 30 <= c.age < 40, the number of
     2-hop paths to each as n, ORDER BY n DESC, id LIMIT 10
  Q5 hop length of a shortest directed path S -> T (max 10 hops)
  Q6 number of distinct c <> S reached by 2 hops where both edges have since in [t0, t1)
  Q7 Q2 for 1,000 start persons from 16 concurrent sessions
  Q8 PageRank (creek only: CALL page_rank; top 10 ids by rank)
Every result is cast to plain SQL types so the three systems' rows compare as text.
"""
import json
import os
import sys
from datetime import datetime

CREEK = "SELECT {cols} FROM creek.cypher('g', $c${q}$c$) r"
AGE = "SELECT {cols} FROM cypher('social', $c${q}$c$) AS ({decl})"


def creek(q, cols):
    return CREEK.format(q=q, cols=", ".join(f"(r->>'{c}')::{t}" for c, t in cols))


def age(q, cols):
    return AGE.format(q=q, cols=", ".join(f"{c}::{t}" for c, t in cols),
                      decl=", ".join(f"{c} agtype" for c, _ in cols))


def epoch(s):
    return int(datetime.strptime(s + "00", "%Y-%m-%d %H:%M:%S%z").timestamp())  # "+00" -> "+0000"


def khop_sql(s, k):
    return ("WITH RECURSIVE r(id, d) AS (SELECT {s}::bigint, 0 UNION "
            "SELECT k.dst, r.d + 1 FROM r JOIN knows k ON k.src = r.id WHERE r.d < {k}) "
            "SELECT count(DISTINCT id) FROM r WHERE id <> {s}").format(s=s, k=k)


def khop(s, k):
    cy = (f"MATCH (a:Person)-[:KNOWS*1..{k}]->(c:Person) WHERE a.id = {s} AND c.id <> {s} "
          f"RETURN count(DISTINCT c.id) AS n")
    return {"creek": creek(cy, [("n", "bigint")]), "age": age(cy, [("n", "bigint")]),
            "sql": khop_sql(s, k)}


def khop_param(s, k):
    """creek's Q2/Q3 with the start as a $s parameter: same text for every start, so concurrent
    calls run as one batch in the creek worker."""
    cy = (f"MATCH (a:Person)-[:KNOWS*1..{k}]->(c:Person) WHERE a.id = $s AND c.id <> $s "
          f"RETURN count(DISTINCT c.id) AS n")
    return (f"SELECT (r->>'n')::bigint FROM creek.cypher('g', $c${cy}$c$, "
            f"jsonb_build_object('s', {s}::bigint)) r")


def main():
    p = json.load(open(sys.argv[1]))
    out = sys.argv[2]
    os.makedirs(out, exist_ok=True)
    jobs = []

    def add(q, label, d):
        for system in ("creek", "age", "sql"):
            if system in d:
                jobs.append((system, q, label, d[system]))

    for st in p["starts"]:
        s = st["id"]
        lab = f"s{s}{st['class'][0]}"
        cy = f"MATCH (a:Person)-[:KNOWS]->(b:Person) WHERE a.id = {s} RETURN b.id AS id"
        add("Q1", lab, {"creek": creek(cy, [("id", "bigint")]), "age": age(cy, [("id", "bigint")]),
                        "sql": f"SELECT b.id FROM knows k JOIN person b ON b.id = k.dst WHERE k.src = {s}"})
        add("Q2", lab, khop(s, 2))
        add("Q3", lab, khop(s, 3))
        cy = (f"MATCH (a:Person)-[:KNOWS]->(b:Person)-[:KNOWS]->(c:Person) "
              f"WHERE a.id = {s} AND c.id <> {s} AND c.age >= 30 AND c.age < 40 "
              f"RETURN c.id AS id, count(*) AS n ORDER BY n DESC, id LIMIT 10")
        cols = [("id", "bigint"), ("n", "bigint")]
        add("Q4", lab, {"creek": creek(cy, cols), "age": age(cy, cols),
                        "sql": ("SELECT c.id, count(*) AS n FROM knows k1 JOIN knows k2 ON k2.src = k1.dst "
                                f"JOIN person c ON c.id = k2.dst WHERE k1.src = {s} AND c.id <> {s} "
                                "AND c.age >= 30 AND c.age < 40 GROUP BY c.id ORDER BY n DESC, c.id LIMIT 10")})
        t0, t1 = p["q6_window"]
        e0, e1 = epoch(t0), epoch(t1)
        w = lambda e, a_, b_: f"{e}.since >= {a_} AND {e}.since < {b_}"
        tc0, tc1 = f"timestamp('{t0[:-3]}')", f"timestamp('{t1[:-3]}')"  # UTC, server timezone UTC
        pat = (f"MATCH (a:Person)-[e1:KNOWS]->(b:Person)-[e2:KNOWS]->(c:Person) "
               f"WHERE a.id = {s} AND c.id <> {s} AND ")
        add("Q6", lab, {
            "creek": creek(pat + w("e1", tc0, tc1) + " AND " + w("e2", tc0, tc1)
                           + " RETURN count(DISTINCT c.id) AS n", [("n", "bigint")]),
            "age": age(pat + w("e1", e0, e1) + " AND " + w("e2", e0, e1)
                       + " RETURN count(DISTINCT c.id) AS n", [("n", "bigint")]),
            "sql": ("SELECT count(DISTINCT k2.dst) FROM knows k1 JOIN knows k2 ON k2.src = k1.dst "
                    f"WHERE k1.src = {s} AND k2.dst <> {s} AND "
                    f"k1.since >= '{t0}' AND k1.since < '{t1}' AND k2.since >= '{t0}' AND k2.since < '{t1}'")})

    for pr in p["q5_pairs"]:
        s, t = pr["src"]["id"], pr["dst"]["id"]
        lab = f"{s}{pr['src']['class'][0]}-{t}{pr['dst']['class'][0]}"
        cy = (f"MATCH p = (a:Person)-[:KNOWS* SHORTEST 1..10]->(b:Person) "
              f"WHERE a.id = {s} AND b.id = {t} RETURN length(p) AS h")
        vid = lambda v: f"(SELECT v FROM cypher('social', $c$MATCH (n:Person) WHERE n.id = {v} RETURN id(n)$c$) AS (v agtype))"
        add("Q5", lab, {
            "creek": creek(cy, [("h", "int")]),
            # AGE 1.8 has no Cypher shortestPath; it ships the SQL function age_shortest_path (BFS).
            "age": (f"SELECT age_length(p)::int FROM age_shortest_path('\"social\"'::agtype, {vid(s)}, {vid(t)}, "
                    "NULL, '\"out\"'::agtype, NULL, '10'::agtype) p"),
            "sql": ("WITH RECURSIVE r(id, d) AS (SELECT {s}::bigint, 0 UNION "
                    "SELECT k.dst, r.d + 1 FROM r JOIN knows k ON k.src = r.id WHERE r.d < 10) "
                    "SELECT min(d) FROM r WHERE id = {t} HAVING min(d) IS NOT NULL").format(s=s, t=t)})

    add("Q8", "top10", {"creek": creek("CALL page_rank('g') RETURN node.id AS id, rank "
                                       "ORDER BY rank DESC LIMIT 10", [("id", "bigint")])})

    with open(os.path.join(out, "jobs.tsv"), "w") as f:
        for j in jobs:
            assert "\t" not in j[3] and "\n" not in j[3]
            f.write("\t".join(j) + "\n")
    for system in ("creek", "age", "sql"):
        with open(os.path.join(out, f"q7.{system}.txt"), "w") as f:
            for s in p["q7_starts"]:
                f.write((khop_param(s, 2) if system == "creek" else khop(s, 2)[system]) + "\n")
    with open(os.path.join(out, "q7.creek_inline.txt"), "w") as f:
        for s in p["q7_starts"]:
            f.write(khop(s, 2)["creek"] + "\n")
    with open(os.path.join(out, "not_expressible.csv"), "w") as f:
        f.write("age,Q8,top10,not expressible: AGE 1.8 has no PageRank\n")
        f.write("sql,Q8,top10,not expressible: no built-in PageRank (an iterative PL/pgSQL loop was not written)\n")
    print(f"{len(jobs)} jobs, {len(p['q7_starts'])} Q7 statements per system")


if __name__ == "__main__":
    main()
