#!/usr/bin/env python3
"""Generates an agent workload log for benchmark/agent_bench (format: creekdb/workload_replay.h).

Model: agent sessions start as a Poisson process; a session is a burst of tool calls, each a short
parameterized read (a person's profile, friends, recent comments, friends of friends, a message and
its author), one after the other with a short think time. Many sessions overlap, so identical statements
with different parameters arrive close together: what cross-query batching can use. Deterministic.

Usage: gen_agent_log.py <ldbc csv dir> <out.log> [--requests N] [--rate requests/s] [--seed S]"""
import argparse, csv, random

STATEMENTS = {
    "profile": "MATCH (n:Person)-[:person_isLocatedIn]->(p:Place) WHERE n.ID = $person RETURN n.firstName, n.lastName, n.birthday, p.name",
    "friends": "MATCH (n:Person)-[r:knows]-(f:Person) WHERE n.ID = $person RETURN f.ID, f.firstName, r.creationDate",
    "comments": "MATCH (n:Person)<-[:comment_hasCreator]-(c:Comment) WHERE n.ID = $person RETURN c.ID, c.creationDate ORDER BY c.creationDate DESC, c.ID DESC LIMIT 10",
    "fof": "MATCH (p:Person)-[:knows]-(:Person)-[:knows]-(f:Person) WHERE p.ID = $person RETURN count(DISTINCT f.ID)",
    "message": "MATCH (m:Comment)-[:comment_hasCreator]->(p:Person) WHERE m.ID = $comment RETURN m.creationDate, m.length, p.firstName",
}
MIX = [("profile", 30), ("friends", 25), ("comments", 20), ("fof", 10), ("message", 15)]

ap = argparse.ArgumentParser()
ap.add_argument("csv")
ap.add_argument("out")
ap.add_argument("--requests", type=int, default=2000)
ap.add_argument("--rate", type=float, default=100.0)
ap.add_argument("--seed", type=int, default=42)
args = ap.parse_args()
rng = random.Random(args.seed)


def ids(name, limit=200000):
    with open(f"{args.csv}/{name}") as f:
        r = csv.reader(f, delimiter="|", quoting=csv.QUOTE_NONE)
        next(r)
        out = []
        for row in r:
            out.append(int(row[0]))
            if len(out) >= limit:
                break
        return out


persons, comments = ids("person_0_0.csv"), ids("comment_0_0.csv")
names, weights = zip(*MIX)
mean_session = 10
session_rate = args.rate / mean_session
requests = []
t = 0.0
while len(requests) < args.requests:
    t += rng.expovariate(session_rate) * 1000
    at = t
    person = rng.choice(persons)
    for _ in range(max(1, int(rng.expovariate(1 / mean_session)))):
        kind = rng.choices(names, weights)[0]
        if kind == "message":
            params = f"comment={rng.choice(comments)}"
        else:
            # An agent walks around the same few people.
            if rng.random() < 0.3:
                person = rng.choice(persons)
            params = f"person={person}"
        requests.append((at, STATEMENTS[kind], params))
        at += rng.expovariate(1 / 20.0)
requests.sort(key=lambda r: r[0])
requests = requests[: args.requests]
with open(args.out, "w") as f:
    f.write(f"# agent workload, {len(requests)} requests, about {args.rate} requests/s at speed 1, seed {args.seed}\n")
    for at, statement, params in requests:
        f.write(f"{at:.3f}\t{statement}\t{params}\n")
