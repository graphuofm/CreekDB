# creek / AGE / SQL, 10,000,000 edges

Graph: 1,000,000 persons, 10,000,000 knows edges (seed 20261206, out-degree max 213585, median 3).
Each Q1-Q6/Q8 cell: 2 warm-up runs, then 10 measured runs, client wall time (pgdrv, libpq); median / p99 in ms; per-query timeout 60 s (a timed-out run ends that cell and counts as the timeout value). Q7: 1,000 Q2 statements over 16 sessions.

Machine: 13th Gen Intel(R) Core(TM) i9-13900K, 32 logical CPUs, 62 GiB RAM; PostgreSQL 18.6, AGE 1.8.0, creek worker 0.1.0 with creek.gpu_memory_mb=2048.

GPU (shared with other users; numbers are indicative only when it is busy):
```
## nvidia-smi before (2026-12-08 02:17:09)
index, name, driver_version, memory.used [MiB], memory.total [MiB], utilization.gpu [%]
0, NVIDIA RTX A5000, 560.35.05, 19746 MiB, 24564 MiB, 0 %
pid, used_gpu_memory [MiB]
2896044, 14658 MiB
2625028, 5000 MiB
## nvidia-smi after load (creek worker pid 2792745) (2026-12-08 02:18:44)
index, name, driver_version, memory.used [MiB], memory.total [MiB], utilization.gpu [%]
0, NVIDIA RTX A5000, 560.35.05, 15750 MiB, 24564 MiB, 0 %
pid, used_gpu_memory [MiB]
2896044, 14658 MiB
2792745, 1004 MiB
## nvidia-smi after (2026-12-08 03:01:44)
index, name, driver_version, memory.used [MiB], memory.total [MiB], utilization.gpu [%]
0, NVIDIA RTX A5000, 560.35.05, 15760 MiB, 24564 MiB, 0 %
pid, used_gpu_memory [MiB]
2896044, 14658 MiB
2792745, 1014 MiB
```

## Load (not included in query times)

| system | step | ms | detail |
|---|---|---|---|
| data | generate | 34736.4 | gen_graph.py |
| postgres | copy | 4435.2 | COPY person + knows (person PK built during COPY) |
| sql | indexes | 2738.4 | knows(src) knows(dst) + ANALYZE |
| creek | refresh | 867.3 | {"rels": {"KNOWS": 10000000}, "graph": "g", "nodes": {"Person": 1000000}, "load_ms": 200.853, "read_ms": 653.694, "total |
| age | create_graph | 51558.1 | load_age.sql: vertices + edges + 4 indexes + ANALYZE |

## Queries (median / p99 ms)

| query | params | creek | AGE | SQL | rows | cross-check |
|---|---|---|---|---|---|---|
| Q1 | s164435l | 0.24 / 0.28 | 0.18 / 0.20 | 0.04 / 0.05 | 1 | agree (age, creek, sql; 1 rows) |
| Q1 | s231509h | 0.55 / 0.97 | 0.54 / 0.58 | 0.29 / 0.35 | 272 | agree (age, creek, sql; 272 rows) |
| Q1 | s44252h | 0.55 / 0.84 | 0.72 / 0.79 | 0.41 / 0.49 | 390 | agree (age, creek, sql; 390 rows) |
| Q1 | s796360l | 0.40 / 0.59 | 0.13 / 0.19 | 0.04 / 0.05 | 3 | agree (age, creek, sql; 3 rows) |
| Q2 | s164435l | 0.73 / 0.74 | 0.20 / 0.24 | 0.06 / 0.07 | 1 | agree (age, creek, sql; 1 rows) |
| Q2 | s231509h | 23.66 / 25.86 | 13540.13 / 14846.88 | 567.38 / 594.03 | 1 | agree (age, creek, sql; 1 rows) |
| Q2 | s44252h | 28.73 / 30.95 | 12558.33 / 14545.14 | 639.71 / 659.63 | 1 | agree (age, creek, sql; 1 rows) |
| Q2 | s796360l | 0.79 / 0.89 | 0.61 / 10.95 | 0.14 / 0.17 | 1 | agree (age, creek, sql; 1 rows) |
| Q3 | s164435l | 1.17 / 1.19 | 85.49 / 88.52 | 17.47 / 22.11 | 1 | agree (age, creek, sql; 1 rows) |
| Q3 | s231509h | 313.08 / 474.76 | timeout (60000 ms) | 6596.48 / 7009.69 | 1 | agree (creek, sql; 1 rows); not run: age timeout |
| Q3 | s44252h | 301.96 / 534.30 | timeout (60000 ms) | 6543.44 / 6759.59 | 1 | agree (creek, sql; 1 rows); not run: age timeout |
| Q3 | s796360l | 14.24 / 14.95 | 5400.31 / 5525.13 | 431.55 / 473.97 | 1 | agree (age, creek, sql; 1 rows) |
| Q4 | s164435l | 0.65 / 0.73 | 0.66 / 0.69 | 31.88 / 34.31 | 0 | agree (age, creek, sql; 0 rows) |
| Q4 | s231509h | 5.25 / 6.07 | 11831.92 / 12247.80 | 1896.23 / 2028.47 | 10 | agree (age, creek, sql; 10 rows) |
| Q4 | s44252h | 4.69 / 4.80 | 10366.08 / 10545.97 | 1735.95 / 1818.43 | 10 | agree (age, creek, sql; 10 rows) |
| Q4 | s796360l | 1.17 / 1.33 | 1.03 / 1.21 | 30.41 / 32.60 | 10 | agree (age, creek, sql; 10 rows) |
| Q5 | 231509h-1l | 1.85 / 2.14 | 1115.06 / 1318.06 | timeout (60000 ms) | 1 | agree (age, creek; 1 rows); not run: sql timeout |
| Q5 | 231509h-628757l | 2.69 / 2.78 | 1399.24 / 1424.76 | timeout (60000 ms) | 1 | agree (age, creek; 1 rows); not run: sql timeout |
| Q5 | 796360l-5l | 0.98 / 1.18 | 584.59 / 612.49 | 59092.12 / 60000.00 (1 t/o) | 1 | agree (age, creek; 1 rows); not run: sql some_timeouts |
| Q5 | 796360l-628757l | 2.92 / 3.09 | 1326.67 / 1480.24 | 57528.32 / 59733.00 | 1 | agree (age, creek, sql; 1 rows) |
| Q6 | s164435l | 0.69 / 0.83 | 0.43 / 0.46 | 0.07 / 0.08 | 1 | agree (age, creek, sql; 1 rows) |
| Q6 | s231509h | 1.78 / 1.89 | 232.18 / 265.56 | 76.19 / 98.33 | 1 | agree (age, creek, sql; 1 rows) |
| Q6 | s44252h | 1.84 / 2.07 | 685.91 / 712.71 | 146.84 / 173.62 | 1 | agree (age, creek, sql; 1 rows) |
| Q6 | s796360l | 1.42 / 1.58 | 0.47 / 0.50 | 0.07 / 0.09 | 1 | agree (age, creek, sql; 1 rows) |
| Q8 | top10 | 30.36 / 30.53 | n/e | n/e | 10 | agree (creek; 10 rows) |

## Q7: 1,000 x Q2 from concurrent sessions

| system | sessions | wall ms | queries/s | p50 ms | p99 ms | timeouts | errors |
|---|---|---|---|---|---|---|---|
| creek | 16 | 1982.6 | 504.38 | 22.654 | 159.461 | 0 | 0 |
| creek_inline | 16 | 3127.6 | 319.73 | 38.339 | 189.558 | 0 | 0 |
| age | 16 | 129815.8 | 7.70 | 31.855 | 22812.773 | 3 | 0 |
| sql | 16 | 7492.2 | 133.47 | 7.078 | 1116.836 | 0 | 0 |

Q7 cross-check: agree on all 1000 statements; 3 without an answer in some system (timeout or error), the others agree

n/e = not expressible: age Q8: not expressible: AGE 1.8 has no PageRank; sql Q8: not expressible: no built-in PageRank (an iterative PL/pgSQL loop was not written)

Parameters (degree class: high = top 1% by out-degree, low = out-degree <= median): 231509 (high, outdeg 272), 44252 (high, outdeg 390), 796360 (low, outdeg 3), 164435 (low, outdeg 1); Q5 pairs: 231509->628757 (BFS 7 hops), 231509->1 (BFS 3 hops), 796360->628757 (BFS 8 hops), 796360->5 (BFS 3 hops); Q6 window 2018-01-01 00:00:00+00 .. 2020-01-01 00:00:00+00; Q7 starts: 900 uniform (with replacement) over persons with outdeg>=1, 100 from the top 1%.

(The Q7 line above was corrected by hand on 2026-12-08: the summary script had counted the three AGE timeouts as disagreements. creek, creek_inline and sql return the same answer for all 1,000 statements; see crosscheck.txt.)
