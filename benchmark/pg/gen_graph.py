#!/usr/bin/env python3
"""Deterministic social-graph generator for the PostgreSQL benchmark (stdlib only).

    gen_graph.py <edges> <outdir> [--seed N]

Writes, in PostgreSQL COPY text format (tab separated):
  person.tsv  id, name, age (1% NULL), created_at (timestamptz, UTC)
  knows.tsv   src, dst, since (timestamptz, UTC, 2015..2024), weight (float8)
and params.json: the start persons and pairs used by the queries, chosen with the same seed, with
their out-degree and degree class (high = top 1% by out-degree, low = out-degree <= median), plus
the BFS hop distance of every Q5 pair computed here (an independent check of the Q5 answers).

Shape: persons = edges / 10. Chung-Lu style: src and dst drawn independently with weight
(rank+1)^-ALPHA over a random permutation of ids, which gives power-law in- and out-degrees.
No self loops. Parallel edges are kept (a multigraph, like repeated interactions); every query
is defined so that all three systems see the same multiset of edges.
"""
import argparse
import bisect
import itertools
import json
import os
import random
from collections import deque
from datetime import datetime, timedelta, timezone

ALPHA = 0.85
T0 = datetime(2015, 1, 1, tzinfo=timezone.utc)
SPAN_S = 10 * 365 * 86400  # since: 2015-01-01 .. ~2024-12-29


def ts(sec):
    return (T0 + timedelta(seconds=sec)).strftime("%Y-%m-%d %H:%M:%S+00")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("edges", type=int)
    ap.add_argument("outdir")
    ap.add_argument("--seed", type=int, default=20261206)
    a = ap.parse_args()
    m = a.edges
    n = max(100, m // 10)
    rng = random.Random(a.seed)
    os.makedirs(a.outdir, exist_ok=True)

    perm = list(range(1, n + 1))
    rng.shuffle(perm)  # perm[rank] = person id
    cum = list(itertools.accumulate((r + 1) ** -ALPHA for r in range(n)))
    total = cum[-1]

    with open(os.path.join(a.outdir, "person.tsv"), "w") as f:
        for pid in range(1, n + 1):
            age = "\\N" if rng.random() < 0.01 else str(rng.randint(18, 80))
            f.write(f"{pid}\tp{pid}\t{age}\t{ts(rng.randrange(SPAN_S))}\n")

    outdeg = [0] * (n + 1)
    adj = [[] for _ in range(n + 1)]
    rnd, bis = rng.random, bisect.bisect
    written = 0
    with open(os.path.join(a.outdir, "knows.tsv"), "w") as f:
        while written < m:
            k = min(200000, m - written)
            buf = []
            for _ in range(k):
                s = perm[bis(cum, rnd() * total)]
                d = perm[bis(cum, rnd() * total)]
                if s == d:
                    d = perm[bis(cum, rnd() * total)]
                    if s == d:
                        continue
                outdeg[s] += 1
                adj[s].append(d)
                buf.append(f"{s}\t{d}\t{ts(rng.randrange(SPAN_S))}\t{rng.random():.6f}\n")
            f.writelines(buf)
            written += len(buf)

    # Parameters: fixed seed, separate stream so they do not depend on file writing details.
    prng = random.Random(a.seed + 1)
    order = sorted(range(1, n + 1), key=lambda v: (-outdeg[v], v))
    top = order[: max(10, n // 100)]
    med = sorted(outdeg[1:])[n // 2]
    low = [v for v in range(1, n + 1) if 1 <= outdeg[v] <= max(1, med)]

    def info(v):
        return {"id": v, "outdeg": outdeg[v], "class": "high" if v in top_set else "low"}

    top_set = set(top)
    starts = [info(v) for v in prng.sample(top, 2)] + [info(v) for v in prng.sample(low, 2)]

    def bfs(src, limit=10):
        dist = {src: 0}
        q = deque([src])
        while q:
            u = q.popleft()
            if dist[u] >= limit:
                continue
            for w in adj[u]:
                if w not in dist:
                    dist[w] = dist[u] + 1
                    q.append(w)
        return dist

    pairs = []
    for s in [starts[0]["id"], starts[2]["id"]]:
        dist = bfs(s)
        far = max(dist.values())
        # one target at the largest distance and one at distance 3 (if present), lowest id each
        for want in sorted({far, min(3, far)}, reverse=True):
            t = min(v for v, d in dist.items() if d == want)
            pairs.append({"src": info(s), "dst": info(t), "bfs_hops": want})
    batch_pool = [v for v in range(1, n + 1) if outdeg[v] >= 1]
    batch = [prng.choice(batch_pool) for _ in range(900)] + [prng.choice(top) for _ in range(100)]
    prng.shuffle(batch)

    params = {
        "seed": a.seed, "persons": n, "edges": written, "alpha": ALPHA,
        "outdeg_max": outdeg[order[0]], "outdeg_median": med,
        "starts": starts, "q5_pairs": pairs,
        "q6_window": ["2018-01-01 00:00:00+00", "2020-01-01 00:00:00+00"],
        "q7_starts": batch, "q7_note": "900 uniform (with replacement) over persons with outdeg>=1, 100 from the top 1%",
    }
    with open(os.path.join(a.outdir, "params.json"), "w") as f:
        json.dump(params, f, indent=1)
    print(f"persons {n} edges {written} outdeg max {params['outdeg_max']} median {med}")


if __name__ == "__main__":
    main()
