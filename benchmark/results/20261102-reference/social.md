# Benchmark social

Dataset: `generated persons=1000000 degree=10 skew=0.8 seed=42` (<workspace>/wt/testing/build/release/bench_cache/gen_p1000000_d10_s0.8_seed42). Query file: `<workspace>/wt/testing/benchmark/queries/social.bench`.

## Environment

- GPU: NVIDIA RTX A5000, 24564 MiB, 560.35.05
- GPU memory in use by all processes at start: 10680 MiB, 100 % (shared GPU)
- CUDA: toolkit 12.6.85 (build), driver supports 12.6
- CPU: 13th Gen Intel(R) Core(TM) i9-13900K, 32 logical cores
- Memory: 65516016 kB
- Load average at start: 10.02 9.79 7.20 (other agents share this machine)
- Code: b733c27 (with local changes) (<workspace>/wt/testing)
- Reference: Kuzu 0.11.3 shell, all cores, default buffer pool
- Ours: not measured (built without -DCREEKDB_ENGINE_TESTS=ON: Database/Connection not implemented yet)
- Protocol: 3 warm-up + 10 measured runs per query (batches: 1 + 3); median, p5, p95 in ms; answers verified against the reference before timing

## Load

| statement | reference compile+execute ms |
|---|---|
| `CREATE NODE TABLE Person(id INT64, firstName STRING, lastName STRING, gender STRING, birthday DATE, creationDate TIMESTAMP, age INT64, score DOUBLE, PRIMARY KEY(id))` | 11.9 |
| `CREATE NODE TABLE City(id INT64, name STRING, country STRING, population INT64, PRIMARY KEY(id))` | 10.6 |
| `CREATE NODE TABLE Post(id INT64, creationDate TIMESTAMP, length INT64, language STRING, PRIMARY KEY(id))` | 11.0 |
| `CREATE REL TABLE Knows(FROM Person TO Person, since TIMESTAMP, weight DOUBLE)` | 8.8 |
| `CREATE REL TABLE LivesIn(FROM Person TO City, MANY_ONE)` | 8.5 |
| `CREATE REL TABLE HasCreator(FROM Post TO Person, MANY_ONE)` | 8.3 |
| `CREATE REL TABLE Likes(FROM Person TO Post, creationDate TIMESTAMP)` | 8.4 |
| `CREATE REL TABLE Transfer(FROM Person TO Person, amount DOUBLE, ts TIMESTAMP)` | 8.6 |
| `COPY Person FROM "<workspace>/wt/testing/build/release/bench_cache/gen_p1000000_d10_s0.8_seed42/person.csv" (HEADER=true)` | 466.3 |
| `COPY City FROM "<workspace>/wt/testing/build/release/bench_cache/gen_p1000000_d10_s0.8_seed42/city.csv" (HEADER=true)` | 71.6 |
| `COPY Post FROM "<workspace>/wt/testing/build/release/bench_cache/gen_p1000000_d10_s0.8_seed42/post.csv" (HEADER=true)` | 448.7 |
| `COPY Knows FROM "<workspace>/wt/testing/build/release/bench_cache/gen_p1000000_d10_s0.8_seed42/knows.csv" (HEADER=true)` | 1423.7 |
| `COPY LivesIn FROM "<workspace>/wt/testing/build/release/bench_cache/gen_p1000000_d10_s0.8_seed42/lives_in.csv" (HEADER=true)` | 139.1 |
| `COPY HasCreator FROM "<workspace>/wt/testing/build/release/bench_cache/gen_p1000000_d10_s0.8_seed42/has_creator.csv" (HEADER=true)` | 223.5 |
| `COPY Likes FROM "<workspace>/wt/testing/build/release/bench_cache/gen_p1000000_d10_s0.8_seed42/likes.csv" (HEADER=true)` | 612.3 |
| `COPY Transfer FROM "<workspace>/wt/testing/build/release/bench_cache/gen_p1000000_d10_s0.8_seed42/transfer.csv" (HEADER=true)` | 586.2 |

Reference load wall time (one shell process, schema + all COPY): 4.2 s, peak RSS 1582 MiB.

| table | rows |
|---|---|
| Transfer | 4000000 |
| LivesIn | 1000000 |
| Knows | 10000000 |
| HasCreator | 2000000 |
| Post | 2000000 |
| Likes | 5000000 |
| City | 1010 |
| Person | 1000000 |

Reference database file: 800 MiB.


## Queries (ms; warm = median [p5, p95] of compile + execute)

| query | rows | verdict | reference cold | reference warm | ours cold | ours warm | ours wall | speedup |
|---|---|---|---|---|---|---|---|---|
| point_lookup | 1 | reference only | 4.20 | 0.24 [0.20, 0.28] | n/a | n/a [n/a, n/a] | n/a | n/a |
| one_hop | 9 | reference only | 5.49 | 1.20 [1.04, 1.31] | n/a | n/a [n/a, n/a] | n/a | n/a |
| one_hop_in | 1 | reference only | 5.85 | 0.75 [0.64, 0.88] | n/a | n/a [n/a, n/a] | n/a | n/a |
| two_hop_distinct | 1 | reference only | 23.01 | 6.09 [5.52, 6.84] | n/a | n/a [n/a, n/a] | n/a | n/a |
| three_hop_count | 1 | reference only | 12.39 | 5.89 [5.47, 6.47] | n/a | n/a [n/a, n/a] | n/a | n/a |
| scan_filter_count | 1 | reference only | 6.66 | 1.01 [0.94, 1.09] | n/a | n/a [n/a, n/a] | n/a | n/a |
| scan_group_by | 32 | reference only | 23.80 | 17.88 [17.23, 18.14] | n/a | n/a [n/a, n/a] | n/a | n/a |
| join_group_city | 8 | reference only | 44.36 | 39.73 [34.96, 42.86] | n/a | n/a [n/a, n/a] | n/a | n/a |
| edge_scan_aggregate | 4 | reference only | 231.19 | 215.48 [209.39, 223.95] | n/a | n/a [n/a, n/a] | n/a | n/a |
| top_k | 10 | reference only | 4.94 | 2.04 [1.99, 2.19] | n/a | n/a [n/a, n/a] | n/a | n/a |
| in_degree_top | 10 | reference only | 47.32 | 42.66 [41.20, 44.14] | n/a | n/a [n/a, n/a] | n/a | n/a |
| likes_creators | 7 | reference only | 10.90 | 3.17 [2.85, 3.31] | n/a | n/a [n/a, n/a] | n/a | n/a |
| friends_posts_by_language | 8 | reference only | 21.50 | 13.57 [13.17, 18.43] | n/a | n/a [n/a, n/a] | n/a | n/a |
| var_length_1_3 | 1 | reference only | 7.49 | 1.36 [1.20, 1.45] | n/a | n/a [n/a, n/a] | n/a | n/a |
| shortest_path | 1 | reference only | 76.94 | 49.76 [42.53, 51.74] | n/a | n/a [n/a, n/a] | n/a | n/a |
| triangles_sample | 1 | reference only | 432.57 | 344.12 [338.12, 353.17] | n/a | n/a [n/a, n/a] | n/a | n/a |

## Batches (ms for the whole batch, median; QPS = parameter sets per second)

| batch | n | verdict | reference n singles | reference QPS | ours executeBatch | ours QPS | ours n singles | ours singles QPS | speedup |
|---|---|---|---|---|---|---|---|---|---|
| point_lookup_batch | 1 | reference only | 0.22 | 4545 | n/a | n/a | n/a | n/a | n/a |
| point_lookup_batch | 16 | reference only | 2.53 | 6324 | n/a | n/a | n/a | n/a | n/a |
| point_lookup_batch | 256 | reference only | 46.09 | 5554 | n/a | n/a | n/a | n/a | n/a |
| point_lookup_batch | 4096 | reference only | 832.37 | 4921 | n/a | n/a | n/a | n/a | n/a |
| point_lookup_batch | 16384 | reference only | 2801.57 | 5848 | n/a | n/a | n/a | n/a | n/a |
| one_hop_batch | 1 | reference only | 1.39 | 719 | n/a | n/a | n/a | n/a | n/a |
| one_hop_batch | 16 | reference only | 23.15 | 691 | n/a | n/a | n/a | n/a | n/a |
| one_hop_batch | 256 | reference only | 335.25 | 764 | n/a | n/a | n/a | n/a | n/a |
| one_hop_batch | 4096 | reference only | 4287.95 | 955 | n/a | n/a | n/a | n/a | n/a |
| two_hop_batch | 1 | reference only | 1.98 | 505 | n/a | n/a | n/a | n/a | n/a |
| two_hop_batch | 16 | reference only | 30.47 | 525 | n/a | n/a | n/a | n/a | n/a |
| two_hop_batch | 256 | reference only | 466.36 | 549 | n/a | n/a | n/a | n/a | n/a |
| two_hop_batch | 1024 | reference only | 1757.94 | 582 | n/a | n/a | n/a | n/a | n/a |

Load average at end: 10.02 9.79 7.20.
