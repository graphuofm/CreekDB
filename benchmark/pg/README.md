# creek vs Apache AGE vs plain SQL, over the same PostgreSQL tables

Three ways to answer the same graph questions on one PostgreSQL 18 server and one copy of the data:

| system | how the query runs |
|---|---|
| creek  | `creek.cypher('g', ...)`: Cypher on the CreekDB engine in the creek GPU worker, over a snapshot of `person` / `knows` loaded by `creek.refresh` |
| age    | Apache AGE 1.8.0 `cypher('social', ...)`: Cypher translated to PostgreSQL plans, CPU, over AGE's own label tables built from the same rows |
| sql    | plain SQL on `person` / `knows`: joins and `WITH RECURSIVE` |

## Running

```bash
# once: stage the creek build and build AGE into build/pgext (no file goes into the conda env)
scripts/build.sh creek
benchmark/pg/stage_creek.sh build/release          # copies creek and libcreekdb out of the build directory
conda create -n creekdb-agebuild -c conda-forge bison flex make   # build tools AGE needs, separate env
benchmark/pg/build_age.sh                          # downloads apache-age-1.8.0-src.tar.gz, checks SHA-512

benchmark/pg/run.sh 100000          # edges; also 1000000 and 10000000, which take much longer
```
Options by environment: `REPS` (10), `WARMUP` (2), `TIMEOUT_MS` (60000), `THREADS` (16), `GPU_MB` (1024,
the creek worker's GPU memory limit), `OUT`. Output in `benchmark/pg/results/<edges>_<date>/`:
`results.csv` (system, query, size, params, median_ms, p99_ms, timeouts, rows, reps, status,
throughput_qps, crosscheck), `summary.md`, `crosscheck.txt`, `queries.tsv` (every SQL text that ran),
`params.json`, `loads.csv`, `gpu.txt` (nvidia-smi before, after load, after).

Each run: a private server in a `mktemp -d` directory (unix socket only, `listen_addresses=''`,
`shared_preload_libraries='creek,age'`, `timezone=UTC`, fsync off), stopped with `pg_ctl stop` at the
end or on failure; only that directory is removed. The driver `pgdrv.c` (libpq, built by run.sh) is
the one client for all three systems; times are client wall time including fetching all rows.

## Data

`gen_graph.py <edges>`: deterministic (seed 20261206), persons = edges / 10,
`person(id bigint primary key, name text, age int, created_at timestamptz)` (1% NULL age),
`knows(src bigint, dst bigint, since timestamptz, weight float8)`, since uniform over 2015-2024.
Power-law in- and out-degrees (Chung-Lu, weight (rank+1)^-0.85); no self loops; parallel edges kept,
and every query is defined on the same multiset of edges. Loaded once with COPY.

Start persons (fixed seed, in `params.json`): 2 high-degree (top 1% by out-degree) and 2 low-degree
(out-degree <= median) persons for Q1-Q4 and Q6; Q5 pairs from one high and one low start, each to the
farthest reachable person and to one 3 hops away, with the hop distance computed by BFS in the
generator (an independent check of Q5); Q7 uses 900 starts uniform over persons with out-degree >= 1
plus 100 from the top 1%.

## Queries

| | meaning | creek | AGE | SQL |
|---|---|---|---|---|
| Q1 | out-neighbours of S (ids, multiset) | `MATCH (a)-[:KNOWS]->(b)` | same Cypher | join knows, person |
| Q2 | distinct persons reachable in 1..2 hops, S excluded | `-[:KNOWS*1..2]->`, `count(DISTINCT)` | same Cypher | `WITH RECURSIVE` on (id, depth) with `UNION` |
| Q3 | the same in 1..3 hops | `*1..3` | same Cypher | same, depth 3 |
| Q4 | friends of friends with 30 <= age < 40, `count(*)` paths, `ORDER BY n DESC, id LIMIT 10` | 2-hop pattern | same Cypher | 2 joins + GROUP BY |
| Q5 | shortest directed path length S -> T, max 10 | `* SHORTEST 1..10`, `length(p)` | `age_shortest_path(..., 'out', max 10)` (a SQL function, AGE has no Cypher shortestPath) | `WITH RECURSIVE` on (id, depth) to depth 10, `min(depth)` |
| Q6 | distinct c <> S over 2 hops with both edges' `since` in [2018-01-01, 2020-01-01) | timestamp comparison | epoch-seconds comparison (see below) | timestamptz comparison |
| Q7 | Q2 for 1,000 starts from 16 concurrent sessions; throughput, p50/p99 | the start as a parameter (`creek.cypher(g, q, jsonb_build_object('s', S))`); `creek_inline` writes it into the text | literals | literals |
| Q8 | PageRank, top 10 | `CALL page_rank('g')` (Kuzu defaults: damping 0.85, 20 iterations) | not expressible | not expressible |

Cross-check: the first measured run of each cell is kept (rows sorted) and the three systems must give
identical rows; Q5 must also equal the generator's BFS distance; Q7 is compared statement by
statement. A disagreement is printed with the SQL and the rows in `crosscheck.txt` and flagged in
`summary.md`.

Measurement: per cell `WARMUP` unmeasured runs, then `REPS` runs; median and p99 (nearest rank).
`statement_timeout` = `TIMEOUT_MS`; a timed-out run counts at the timeout value and ends that cell
(the remaining repetitions would only time out again); the CSV keeps it (`status=timeout`, `reps` =
runs done). Systems run one after another, never at the same time.

## Fairness notes

- **creek works on a snapshot.** `creek.refresh` copies the mapped tables into the GPU worker;
  changes made after it are not visible until the next refresh (following changes by logical decoding
  is planned). AGE and SQL always read the live tables. Refresh time is
  reported in the load table, not in query times. The refresh also projects the graph (named `g`) that Q8's `page_rank('g')` uses.
- **AGE has its own copy too.** AGE stores the graph in its label tables (`social."Person"`,
  `social."KNOWS"`) with agtype properties, so it is built from the same rows by `load_age.sql`
  (INSERT ... SELECT with graphid = (label, person.id)), timed separately. Indexes given to AGE:
  GIN on vertex properties, btree on the `id` property expression, btree on edge `start_id`, `end_id`.
  agtype has no timestamp: `since` is stored as epoch seconds and Q6 compares numbers.
- **SQL baseline indexes:** `person` primary key, `knows(src)`, `knows(dst)`, ANALYZE.
- creek's worker is one process: Q7's 16 sessions queue at it, whereas AGE and SQL run in 16
  backends in parallel on the CPU. Calls queued together with the same query text and parameter
  types run as one batched GPU execution, so creek's Q7 passes the start as a parameter (how a client
  is meant to call it); `creek_inline` (start in the text, every call runs alone) is reported too.
- A cancelled creek statement does not stop the worker's query; run.sh sets `creek.query_timeout_ms`
  to the statement timeout so a timed-out query cannot hold the worker longer.
- The GPU of the machine these results come from is shared with other users; `gpu.txt` records what
  they held before and after. When it is busy, creek numbers are indicative only. The creek worker's
  GPU memory is capped at `GPU_MB`.
- Q5 in SQL is the plain recursive form without early termination (it explores to depth 10); Q8 is
  not written for AGE/SQL instead of inventing a slow iterative version.
