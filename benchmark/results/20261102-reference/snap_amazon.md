# Benchmark snap_amazon

Dataset: `ladybug:snap/amazon0601/csv` (<workspace>/ladybug/dataset/snap/amazon0601/csv). Query file: `<workspace>/wt/testing/benchmark/queries/snap_amazon.bench`.

## Environment

- GPU: NVIDIA RTX A5000, 24564 MiB, 560.35.05
- GPU memory in use by all processes at start: 12662 MiB, 100 % (shared GPU)
- CUDA: toolkit 12.6.85 (build), driver supports 12.6
- CPU: 13th Gen Intel(R) Core(TM) i9-13900K, 32 logical cores
- Memory: 65516016 kB
- Load average at start: 11.48 10.46 8.44 (other agents share this machine)
- Code: 459745f (<workspace>/wt/testing)
- Reference: Kuzu 0.11.3 shell, all cores, default buffer pool
- Ours: not measured (built without -DCREEKDB_ENGINE_TESTS=ON: Database/Connection not implemented yet)
- Protocol: 3 warm-up + 10 measured runs per query (batches: 1 + 3); median, p5, p95 in ms; answers verified against the reference before timing

## Load

| statement | reference compile+execute ms |
|---|---|
| `CREATE NODE TABLE account(ID INT64 PRIMARY KEY)` | 9.8 |
| `CREATE REL TABLE follows(FROM account TO account)` | 6.5 |
| `COPY account FROM "<workspace>/ladybug/dataset/snap/amazon0601/csv/amazon-nodes.csv"` | 139.2 |
| `COPY follows FROM "<workspace>/ladybug/dataset/snap/amazon0601/csv/amazon-edges.csv" (DELIM="\\t")` | 452.7 |

Reference load wall time (one shell process, schema + all COPY): 0.7 s, peak RSS 407 MiB.

| table | rows |
|---|---|
| follows | 3387388 |
| account | 403394 |

Reference database file: 61 MiB.


## Queries (ms; warm = median [p5, p95] of compile + execute)

| query | rows | verdict | reference cold | reference warm | ours cold | ours warm | ours wall | speedup |
|---|---|---|---|---|---|---|---|---|
| out_degree_top | 10 | reference only | 49.38 | 43.47 [38.97, 59.80] | n/a | n/a [n/a, n/a] | n/a | n/a |
| khop_2_count | 1 | reference only | 7.14 | 1.98 [1.85, 2.50] | n/a | n/a [n/a, n/a] | n/a | n/a |
| var_length_1_3 | 1 | reference only | 9.39 | 1.23 [1.18, 1.40] | n/a | n/a [n/a, n/a] | n/a | n/a |
| reach_1_5_distinct | 1 | reference only | 90.97 | 51.91 [50.44, 56.92] | n/a | n/a [n/a, n/a] | n/a | n/a |
| shortest_path_length | 1 | reference only | 140.48 | 28.16 [25.26, 31.30] | n/a | n/a [n/a, n/a] | n/a | n/a |
| all_shortest_count | 1 | reference only | 52.68 | 22.05 [19.53, 24.17] | n/a | n/a [n/a, n/a] | n/a | n/a |
| single_source_shortest_lengths | 6 | reference only | 109.95 | 4.26 [3.75, 4.66] | n/a | n/a [n/a, n/a] | n/a | n/a |

## Batches (ms for the whole batch, median; QPS = parameter sets per second)

| batch | n | verdict | reference n singles | reference QPS | ours executeBatch | ours QPS | ours n singles | ours singles QPS | speedup |
|---|---|---|---|---|---|---|---|---|---|
| shortest_path_batch | 1 | reference only | 22.83 | 44 | n/a | n/a | n/a | n/a | n/a |
| shortest_path_batch | 16 | reference only | 427.78 | 37 | n/a | n/a | n/a | n/a | n/a |
| shortest_path_batch | 64 | reference only | 2093.96 | 31 | n/a | n/a | n/a | n/a | n/a |
| khop_2_batch | 1 | reference only | 2.66 | 376 | n/a | n/a | n/a | n/a | n/a |
| khop_2_batch | 16 | reference only | 29.40 | 544 | n/a | n/a | n/a | n/a | n/a |
| khop_2_batch | 256 | reference only | 426.32 | 600 | n/a | n/a | n/a | n/a | n/a |
| khop_2_batch | 1024 | reference only | 1582.13 | 647 | n/a | n/a | n/a | n/a | n/a |

Load average at end: 16.27 11.71 8.91.
