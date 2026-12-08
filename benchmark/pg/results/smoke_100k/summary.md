# creekdb / AGE / SQL, 100,000 edges

**Smoke run on a shared GPU, not a benchmark** (2026-12-06, run once to check the drivers; creek staged from the creek worktree build at ac161d1).

Graph: 10,000 persons, 100,000 knows edges (seed 20261206, out-degree max 4821, median 4).
Each Q1-Q6/Q8 cell: 2 warm-up runs, then 10 measured runs, client wall time (pgdrv, libpq); median / p99 in ms; per-query timeout 60 s (a timed-out run ends that cell and counts as the timeout value). Q7: 1,000 Q2 statements over 16 sessions.

Machine: 13th Gen Intel(R) Core(TM) i9-13900K, 32 logical CPUs, 62 GiB RAM; PostgreSQL 18.6, AGE 1.8.0, creek worker 0.1.0 with creek.gpu_memory_mb=1024.

GPU (shared with other users; numbers are indicative only when it is busy):
```
## nvidia-smi before (2026-12-06 23:42:01)
index, name, driver_version, memory.used [MiB], memory.total [MiB], utilization.gpu [%]
0, NVIDIA RTX A5000, 560.35.05, 14741 MiB, 24564 MiB, 0 %
pid, used_gpu_memory [MiB]
2896044, 14658 MiB
## nvidia-smi after load (creek worker pid 1004903) (2026-12-06 23:42:04)
index, name, driver_version, memory.used [MiB], memory.total [MiB], utilization.gpu [%]
0, NVIDIA RTX A5000, 560.35.05, 14982 MiB, 24564 MiB, 0 %
pid, used_gpu_memory [MiB]
2896044, 14658 MiB
1004903, 236 MiB
## nvidia-smi after (2026-12-06 23:48:57)
index, name, driver_version, memory.used [MiB], memory.total [MiB], utilization.gpu [%]
0, NVIDIA RTX A5000, 560.35.05, 14990 MiB, 24564 MiB, 0 %
pid, used_gpu_memory [MiB]
2896044, 14658 MiB
1004903, 244 MiB
```

## Load (not included in query times)

| system | step | ms | detail |
|---|---|---|---|
| data | generate | 783.2 | gen_graph.py |
| postgres | copy | 145.0 | COPY person + knows (person PK built during COPY) |
| sql | indexes | 154.8 | knows(src) knows(dst) + ANALYZE |
| creek | refresh | 271.3 | {"rels": {"KNOWS": 100000}, "graph": "g", "nodes": {"Person": 10000}, "load_ms": 241.361, "read_ms": 17.795, "total_ms": |
| creek | project_graph | 11.5 | for Q8 page_rank |
| age | create_graph | 1207.9 | load_age.sql: vertices + edges + 4 indexes + ANALYZE |

## Queries (median / p99 ms)

| query | params | creek | AGE | SQL | rows | cross-check |
|---|---|---|---|---|---|---|
| Q1 | s1456h | 2.13 / 2.37 | 2.66 / 2.96 | 0.87 / 1.00 | 539 | agree (age, creek, sql; 539 rows) |
| Q1 | s2159l | 0.61 / 0.63 | 0.30 / 0.32 | 0.13 / 0.17 | 4 | agree (age, creek, sql; 4 rows) |
| Q1 | s2184l | 0.68 / 0.90 | 0.30 / 0.34 | 0.13 / 0.14 | 4 | agree (age, creek, sql; 4 rows) |
| Q1 | s8636h | 1.83 / 2.00 | 1.87 / 1.98 | 1.49 / 1.65 | 371 | agree (age, creek, sql; 371 rows) |
| Q2 | s1456h | 3.31 / 3.58 | 1267.04 / 1396.35 | 28.86 / 30.50 | 1 | agree (age, creek, sql; 1 rows) |
| Q2 | s2159l | 1.96 / 2.48 | 12.65 / 18.48 | 3.50 / 4.00 | 1 | agree (age, creek, sql; 1 rows) |
| Q2 | s2184l | 2.02 / 2.17 | 0.96 / 1.20 | 0.24 / 0.37 | 1 | agree (age, creek, sql; 1 rows) |
| Q2 | s8636h | 2.68 / 2.83 | 838.10 / 870.70 | 25.67 / 34.17 | 1 | agree (age, creek, sql; 1 rows) |
| Q3 | s1456h | 5.96 / 6.33 | timeout (60000 ms) | 129.78 / 136.62 | 1 | agree (creek, sql; 1 rows); not run: age timeout |
| Q3 | s2159l | 3.96 / 4.06 | 7332.63 / 8380.92 | 46.06 / 70.23 | 1 | agree (age, creek, sql; 1 rows) |
| Q3 | s2184l | 2.69 / 2.82 | 187.00 / 190.56 | 17.61 / 19.61 | 1 | agree (age, creek, sql; 1 rows) |
| Q3 | s8636h | 6.52 / 6.98 | timeout (60000 ms) | 116.68 / 128.19 | 1 | agree (creek, sql; 1 rows); not run: age timeout |
| Q4 | s1456h | 2.37 / 2.63 | 241.18 / 251.13 | 14.87 / 15.82 | 10 | agree (age, creek, sql; 10 rows) |
| Q4 | s2159l | 2.52 / 2.74 | 15.46 / 15.75 | 3.50 / 3.69 | 10 | agree (age, creek, sql; 10 rows) |
| Q4 | s2184l | 2.15 / 2.54 | 11.64 / 12.00 | 1.16 / 1.28 | 10 | agree (age, creek, sql; 10 rows) |
| Q4 | s8636h | 2.65 / 2.81 | 161.60 / 186.82 | 13.79 / 14.78 | 10 | agree (age, creek, sql; 10 rows) |
| Q5 | 2184l-1l | 1.24 / 1.97 | 9.05 / 9.83 | 411.23 / 449.74 | 1 | agree (age, creek, sql; 1 rows) |
| Q5 | 2184l-3351l | 2.25 / 2.32 | 14.60 / 15.02 | 615.18 / 664.69 | 1 | agree (age, creek, sql; 1 rows) |
| Q5 | 8636h-10l | 1.60 / 2.23 | 18.11 / 19.02 | 748.98 / 948.89 | 1 | agree (age, creek, sql; 1 rows) |
| Q5 | 8636h-242l | 1.78 / 2.47 | 13.23 / 17.52 | 923.51 / 977.40 | 1 | agree (age, creek, sql; 1 rows) |
| Q6 | s1456h | 2.18 / 2.36 | 92.71 / 98.20 | 12.20 / 14.51 | 1 | agree (age, creek, sql; 1 rows) |
| Q6 | s2159l | 2.59 / 2.68 | 8.16 / 8.32 | 1.13 / 1.24 | 1 | agree (age, creek, sql; 1 rows) |
| Q6 | s2184l | 2.07 / 2.21 | 0.91 / 1.03 | 0.19 / 0.20 | 1 | agree (age, creek, sql; 1 rows) |
| Q6 | s8636h | 2.41 / 2.67 | 65.26 / 71.71 | 15.18 / 16.54 | 1 | agree (age, creek, sql; 1 rows) |
| Q8 | top10 | 2.16 / 2.25 | n/e | n/e | 10 | agree (creek; 10 rows) |

## Q7: 1,000 x Q2 from concurrent sessions

| system | sessions | wall ms | queries/s | p50 ms | p99 ms | timeouts | errors |
|---|---|---|---|---|---|---|---|
| creek | 16 | 1026.6 | 974.14 | 16.254 | 19.178 | 0 | 0 |
| age | 16 | 10587.8 | 94.45 | 7.946 | 1369.496 | 0 | 0 |
| sql | 16 | 245.7 | 4069.36 | 1.506 | 25.290 | 0 | 0 |

Q7 cross-check: agree on all 1000 statements

n/e = not expressible: age Q8: not expressible: AGE 1.8 has no PageRank; sql Q8: not expressible: no built-in PageRank (an iterative PL/pgSQL loop was not written)

Parameters (degree class: high = top 1% by out-degree, low = out-degree <= median): 8636 (high, outdeg 371), 1456 (high, outdeg 539), 2184 (low, outdeg 4), 2159 (low, outdeg 4); Q5 pairs: 8636->242 (BFS 5 hops), 8636->10 (BFS 3 hops), 2184->3351 (BFS 7 hops), 2184->1 (BFS 3 hops); Q6 window 2018-01-01 00:00:00+00 .. 2020-01-01 00:00:00+00; Q7 starts: 900 uniform (with replacement) over persons with outdeg>=1, 100 from the top 1%.
