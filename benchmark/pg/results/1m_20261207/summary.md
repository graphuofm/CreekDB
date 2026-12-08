# creekdb / AGE / SQL, 1,000,000 edges

Graph: 100,000 persons, 1,000,000 knows edges (seed 20261206, out-degree max 31772, median 3).
Each Q1-Q6/Q8 cell: 2 warm-up runs, then 10 measured runs, client wall time (pgdrv, libpq); median / p99 in ms; per-query timeout 60 s (a timed-out run ends that cell and counts as the timeout value). Q7: 1,000 Q2 statements over 16 sessions.

Machine: 13th Gen Intel(R) Core(TM) i9-13900K, 32 logical CPUs, 62 GiB RAM; PostgreSQL 18.6, AGE 1.8.0, creek worker 0.1.0 with creek.gpu_memory_mb=1024.

GPU (shared with other users; numbers are indicative only when it is busy):
```
## nvidia-smi before (2026-12-07 22:51:23)
index, name, driver_version, memory.used [MiB], memory.total [MiB], utilization.gpu [%]
0, NVIDIA RTX A5000, 560.35.05, 14741 MiB, 24564 MiB, 0 %
pid, used_gpu_memory [MiB]
2896044, 14658 MiB
## nvidia-smi after load (creek worker pid 2098176) (2026-12-07 22:51:31)
index, name, driver_version, memory.used [MiB], memory.total [MiB], utilization.gpu [%]
0, NVIDIA RTX A5000, 560.35.05, 15110 MiB, 24564 MiB, 0 %
pid, used_gpu_memory [MiB]
2896044, 14658 MiB
2098176, 364 MiB
## nvidia-smi after (2026-12-07 23:06:11)
index, name, driver_version, memory.used [MiB], memory.total [MiB], utilization.gpu [%]
0, NVIDIA RTX A5000, 560.35.05, 20128 MiB, 24564 MiB, 0 %
pid, used_gpu_memory [MiB]
2896044, 14658 MiB
2098176, 374 MiB
2117335, 5002 MiB
```

## Load (not included in query times)

| system | step | ms | detail |
|---|---|---|---|
| data | generate | 2492.0 | gen_graph.py |
| postgres | copy | 441.9 | COPY person + knows (person PK built during COPY) |
| sql | indexes | 288.9 | knows(src) knows(dst) + ANALYZE |
| creek | refresh | 210.7 | {"rels": {"KNOWS": 1000000}, "graph": "g", "nodes": {"Person": 100000}, "load_ms": 142.950, "read_ms": 61.604, "total_ms |
| age | create_graph | 3810.3 | load_age.sql: vertices + edges + 4 indexes + ANALYZE |

## Queries (median / p99 ms)

| query | params | creek | AGE | SQL | rows | cross-check |
|---|---|---|---|---|---|---|
| Q1 | s15362l | 0.26 / 0.62 | 0.12 / 0.14 | 0.04 / 0.04 | 1 | agree (age, creek, sql; 1 rows) |
| Q1 | s21574l | 0.26 / 0.30 | 0.12 / 0.14 | 0.04 / 0.06 | 2 | agree (age, creek, sql; 2 rows) |
| Q1 | s30896h | 0.35 / 0.65 | 0.24 / 0.32 | 0.11 / 0.13 | 92 | agree (age, creek, sql; 92 rows) |
| Q1 | s74569h | 0.57 / 0.66 | 0.67 / 0.76 | 0.36 / 0.39 | 435 | agree (age, creek, sql; 435 rows) |
| Q2 | s15362l | 0.79 / 0.87 | 0.27 / 1.88 | 0.07 / 0.09 | 1 | agree (age, creek, sql; 1 rows) |
| Q2 | s21574l | 0.87 / 0.90 | 10.11 / 10.44 | 2.34 / 2.66 | 1 | agree (age, creek, sql; 1 rows) |
| Q2 | s30896h | 1.89 / 1.99 | 388.70 / 419.38 | 28.35 / 29.89 | 1 | agree (age, creek, sql; 1 rows) |
| Q2 | s74569h | 5.56 / 6.01 | 2695.10 / 2787.89 | 66.37 / 72.43 | 1 | agree (age, creek, sql; 1 rows) |
| Q3 | s15362l | 1.58 / 1.60 | 205.05 / 218.95 | 21.05 / 21.20 | 1 | agree (age, creek, sql; 1 rows) |
| Q3 | s21574l | 14.86 / 15.53 | 28362.68 / 29506.69 | 152.65 / 175.45 | 1 | agree (age, creek, sql; 1 rows) |
| Q3 | s30896h | 16.83 / 24.05 | timeout (60000 ms) | 349.39 / 364.18 | 1 | agree (creek, sql; 1 rows); not run: age timeout |
| Q3 | s74569h | 36.73 / 41.00 | timeout (60000 ms) | 441.97 / 454.38 | 1 | agree (creek, sql; 1 rows); not run: age timeout |
| Q4 | s15362l | 0.90 / 1.14 | 0.74 / 0.76 | 2.82 / 2.92 | 10 | agree (age, creek, sql; 10 rows) |
| Q4 | s21574l | 1.20 / 1.46 | 8.25 / 8.53 | 4.30 / 4.45 | 10 | agree (age, creek, sql; 10 rows) |
| Q4 | s30896h | 1.51 / 1.81 | 266.51 / 271.89 | 40.35 / 42.53 | 10 | agree (age, creek, sql; 10 rows) |
| Q4 | s74569h | 2.31 / 2.47 | 1634.34 / 1654.50 | 223.65 / 228.14 | 10 | agree (age, creek, sql; 10 rows) |
| Q5 | 15362l-13423l | 2.03 / 2.30 | 90.31 / 91.59 | 3157.57 / 3179.47 | 1 | agree (age, creek, sql; 1 rows) |
| Q5 | 15362l-2l | 0.83 / 0.97 | 9.03 / 9.29 | 3138.45 / 3162.16 | 1 | agree (age, creek, sql; 1 rows) |
| Q5 | 30896h-13423l | 1.21 / 1.31 | 88.93 / 90.70 | 3666.54 / 3820.47 | 1 | agree (age, creek, sql; 1 rows) |
| Q5 | 30896h-1l | 0.93 / 1.10 | 78.75 / 81.31 | 3666.09 / 3767.95 | 1 | agree (age, creek, sql; 1 rows) |
| Q6 | s15362l | 0.47 / 0.50 | 0.41 / 0.45 | 0.06 / 0.08 | 1 | agree (age, creek, sql; 1 rows) |
| Q6 | s21574l | 0.60 / 0.65 | 0.41 / 0.43 | 0.06 / 0.08 | 1 | agree (age, creek, sql; 1 rows) |
| Q6 | s30896h | 1.11 / 1.32 | 31.08 / 31.69 | 5.95 / 6.26 | 1 | agree (age, creek, sql; 1 rows) |
| Q6 | s74569h | 1.22 / 1.50 | 293.01 / 302.31 | 54.26 / 55.26 | 1 | agree (age, creek, sql; 1 rows) |
| Q8 | top10 | 3.11 / 3.24 | n/e | n/e | 10 | agree (creek; 10 rows) |

## Q7: 1,000 x Q2 from concurrent sessions

| system | sessions | wall ms | queries/s | p50 ms | p99 ms | timeouts | errors |
|---|---|---|---|---|---|---|---|
| creek | 16 | 428.6 | 2333.44 | 6.286 | 16.638 | 0 | 0 |
| creek_inline | 16 | 1176.2 | 850.23 | 17.710 | 33.241 | 0 | 0 |
| age | 16 | 31940.0 | 31.31 | 11.672 | 3909.765 | 0 | 0 |
| sql | 16 | 879.3 | 1137.29 | 2.454 | 119.858 | 0 | 0 |

Q7 cross-check: agree on all 1000 statements

n/e = not expressible: age Q8: not expressible: AGE 1.8 has no PageRank; sql Q8: not expressible: no built-in PageRank (an iterative PL/pgSQL loop was not written)

Parameters (degree class: high = top 1% by out-degree, low = out-degree <= median): 30896 (high, outdeg 92), 74569 (high, outdeg 435), 15362 (low, outdeg 1), 21574 (low, outdeg 2); Q5 pairs: 30896->13423 (BFS 7 hops), 30896->1 (BFS 3 hops), 15362->13423 (BFS 8 hops), 15362->2 (BFS 3 hops); Q6 window 2018-01-01 00:00:00+00 .. 2020-01-01 00:00:00+00; Q7 starts: 900 uniform (with replacement) over persons with outdeg>=1, 100 from the top 1%.
