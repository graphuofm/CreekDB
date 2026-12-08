# Benchmark snap_amazon

Dataset: `ladybug:snap/amazon0601/csv` (<workspace>/ladybug/dataset/snap/amazon0601/csv). Query file: `<workspace>/wt/testing/benchmark/queries/snap_amazon.bench`.

## Environment

- GPU: NVIDIA RTX A5000, 24564 MiB, 560.35.05
- GPU memory in use by all processes at start: 10068 MiB, 9 % (shared GPU)
- CUDA: toolkit 12.6.85 (build), driver supports 12.6
- CPU: 13th Gen Intel(R) Core(TM) i9-13900K, 32 logical cores
- Memory: 65516016 kB
- Load average at start: 5.85 7.14 8.98 (other agents share this machine)
- Code: a438c62 (with local changes) (<workspace>/wt/testing)
- Reference: Kuzu 0.11.3 shell, all cores, default buffer pool
- Ours: device memory limit 6144 MiB, database on disk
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

| statement | ours wall ms |
|---|---|
| `CREATE NODE TABLE account(ID INT64 PRIMARY KEY)` | 10.9 |
| `CREATE REL TABLE follows(FROM account TO account)` | 6.7 |
| `COPY account FROM "<workspace>/ladybug/dataset/snap/amazon0601/csv/amazon-nodes.csv"` | 65.4 |
| `COPY follows FROM "<workspace>/ladybug/dataset/snap/amazon0601/csv/amazon-edges.csv" (DELIM="\\t")` | 219.1 |

Ours: load total 0.3 s.

## Queries (ms; warm = median [p5, p95] of compile + execute)

| query | rows | verdict | reference cold | reference warm | ours cold | ours warm | ours wall | speedup | GPU before / after (util, used, processes) |
|---|---|---|---|---|---|---|---|---|---|
| out_degree_top | 10 | verified | 38.18 | 28.87 [26.06, 30.20] | 253.34 | 4.42 [4.41, 4.44] | 4.45 | 6.54x | 0% 10068MiB 4p / 50% 10100MiB 4p |
| khop_2_count | 1 | verified | 10.14 | 2.24 [1.63, 2.61] | 184.10 | 0.38 [0.37, 0.40] | 0.39 | 5.90x | 0% 10100MiB 4p / 31% 10100MiB 4p |
| var_length_1_3 | 1 | verified | 9.97 | 1.27 [1.12, 1.53] | 187.21 | 0.80 [0.79, 0.81] | 0.82 | 1.59x | 0% 10100MiB 4p / 83% 10100MiB 4p |
| reach_1_5_distinct | 1 | verified | 66.27 | 48.66 [42.96, 54.07] | 195.40 | 2.44 [2.42, 2.46] | 2.46 | 19.95x | 0% 10100MiB 4p / 65% 10100MiB 4p |
| shortest_path_length | 1 | verified | 30.41 | 21.41 [17.13, 24.03] | 184.24 | 3.03 [3.01, 3.05] | 3.05 | 7.06x | 0% 10100MiB 4p / 53% 10100MiB 4p |
| all_shortest_count | 1 | verified | 33.53 | 16.43 [14.70, 21.37] | 202.79 | 10.86 [10.74, 27.04] | 10.91 | 1.51x | 0% 10114MiB 5p / 90% 10402MiB 5p |
| single_source_shortest_lengths | 6 | verified | 21.44 | 3.83 [2.94, 4.49] | 184.58 | 0.95 [0.94, 0.96] | 0.97 | 4.03x | 3% 10388MiB 4p / 47% 10388MiB 4p |

## Batches (ms for the whole batch, median; QPS = parameter sets per second)

| batch | n | verdict | reference n singles | reference QPS | ours executeBatch | ours QPS | ours n singles | ours singles QPS | speedup | GPU before / after |
|---|---|---|---|---|---|---|---|---|---|---|
| shortest_path_batch | 1 | verified | 16.12 | 62 | 3.21 | 312 | 3.05 | 327 | 5.03x | 0% 10388MiB 4p / 0% 10388MiB 4p |
| shortest_path_batch | 10 | verified | 145.86 | 69 | 5.22 | 1916 | 30.68 | 326 | 27.94x | 0% 10388MiB 4p / 0% 10388MiB 4p |
| shortest_path_batch | 100 | verified | 1932.74 | 52 | 16.96 | 5897 | 309.98 | 323 | 113.98x | 0% 10388MiB 4p / 67% 12852MiB 4p |
| shortest_path_batch | 1000 | ours fails: std::bad_alloc: out_of_memory: RMM failure at:/tmp/conda-bld-output/bld/rattler-build_librmm/work/cpp/src/mr/detail/limiting_resource_adaptor_impl.cpp:61: Exceeded memory limit 6442450944; Allocated bytes 3425987840; Requested bytes 3221384000 | 22142.39 | 45 | n/a | n/a | n/a | n/a | n/a | 13% 13820MiB 6p / 28% 13156MiB 8p |
| khop_2_batch | 1 | verified | 2.29 | 437 | 1.02 | 984 | 0.66 | 1512 | 2.25x | 5% 13120MiB 8p / 12% 13354MiB 10p |
| khop_2_batch | 10 | verified | 16.96 | 590 | 0.63 | 15768 | 27.91 | 358 | 26.74x | 20% 14157MiB 9p / 39% 13637MiB 6p |
| khop_2_batch | 100 | verified | 132.30 | 756 | 0.74 | 134484 | 41.52 | 2409 | 177.92x | 18% 12910MiB 7p / 27% 12971MiB 10p |
| khop_2_batch | 1000 | verified | 1673.80 | 597 | 6.70 | 149177 | 543.81 | 1839 | 249.69x | 10% 13151MiB 8p / 41% 12932MiB 8p |
| khop_2_batch | 10000 | verified | 17137.07 | 584 | 3.42 | 2925307 | 4190.83 | 2386 | 5013.12x | 0% 12854MiB 4p / 46% 13099MiB 5p |

Load average at end: 10.82 9.34 9.53.
